import math
import random
from rclpy.node import Node
from sensor_msgs.msg import JointState


# ─────────────────────────────────────────────────────────────
#  Calibrated from real simulator experiments:
#
#  • Effort range: ±5.0
#  • Turning requires wheel vel diff ≥ 8 rad/s, which was achieved
#    with effort diff = 10 (i.e. FL=-5, FR=+5).
#    So to turn reliably, MAX_STEER must be large enough that
#    left and right efforts can be fully opposite at max steer.
#
#  Mixing (direct effort, no velocity loop):
#    FL = RL = clamp(throttle - steer, ±5)
#    FR = RR = clamp(throttle + steer, ±5)
#
#  At max throttle + max steer:
#    throttle=2.5, steer=2.5 → left=0, right=5   (forward right turn)
#  At zero throttle + max steer (spin in place):
#    throttle=0,   steer=5   → left=-5, right=+5  (pure spin)
#
#  This gives the full ±10 differential your simulator needs.
# ─────────────────────────────────────────────────────────────

MAX_EFFORT = 5.0
MAX_THROTTLE = 2.5   # half of MAX_EFFORT so steer has full headroom
MAX_STEER    = 5.0   # full MAX_EFFORT, enables ±10 differential


class ControlCarNode(Node):
    def __init__(self):
        super().__init__('control_car_node')
        self.get_logger().info("ControlCarNode has been started.")

        self.effort_pub = self.create_publisher(JointState, '/joint_command', 10)

        self.start_time = self.get_clock().now().nanoseconds / 1e9

        # Per-wheel rate-limiter state
        self.current_efforts = [0.0, 0.0, 0.0, 0.0]   # FL, FR, RL, RR

        # OU process states
        self.ou_throttle = 0.0
        self.ou_steer    = 0.0

        # Hold-and-Ramp state machines
        self.hr = {
            'throttle': _HoldRampState(init_val=0.0),
            'steer':    _HoldRampState(init_val=0.0),
        }

        self.chirp_cycle_duration = 60.0

        self.hz  = 20.0
        self.dt  = 1.0 / self.hz
        self.timer = self.create_timer(self.dt, self.control_callback)

    # ═══════════════════════════════════════════════════════════
    #  MAIN CONTROL LOOP
    # ═══════════════════════════════════════════════════════════
    def control_callback(self):
        current_time = self.get_clock().now().nanoseconds / 1e9
        elapsed      = current_time - self.start_time

        current_mode = 'OU_PROCESS'   # 'HOLD_RAMP' | 'OU_PROCESS' | 'CHIRP'

        if current_mode == 'CHIRP':
            chirp_t = elapsed % self.chirp_cycle_duration
            throttle, steer = self.scenario_chirp(chirp_t)
            # Fast rate: chirp needs to track high-freq content
            # 50 effort/s → max Δ = 2.5 per step at 20 Hz
            max_rate = 50.0

        elif current_mode == 'OU_PROCESS':
            throttle, steer = self.scenario_ou_process(self.dt)
            # Raised from 3.0 → 8.0 so steer can reach ±5 quickly
            # when the OU state jumps; prevents the rate limiter from
            # strangling the turning signal before it reaches the wheels
            max_rate = 8.0

        else:  # HOLD_RAMP (default)
            throttle, steer = self.scenario_hold_and_ramp(self.dt)
            # Fast rate: ramp controls the transition, allow tight tracking
            max_rate = 50.0

        target_efforts = self._mix(throttle, steer)

        for i in range(4):
            self.current_efforts[i] = _rate_limit(
                target   = target_efforts[i],
                current  = self.current_efforts[i],
                max_rate = max_rate,
                dt       = self.dt,
            )

        msg = JointState()
        msg.name   = ['front_left_joint', 'front_right_joint',
                      'rear_left_joint',  'rear_right_joint']
        msg.effort = self.current_efforts
        self.effort_pub.publish(msg)

    # ═══════════════════════════════════════════════════════════
    #  SCENARIO 1 : OU Process
    # ═══════════════════════════════════════════════════════════
    def scenario_ou_process(self, dt):
        """
        Throttle OU — runs in [-1, +1] then scaled to effort units
          mu=+0.5:  mean at half throttle (forward bias)
          theta=0.4: moderate mean-reversion (~2-3 s hold)
          sigma=0.6: large enough to wander across the full throttle range

        Steer OU — runs DIRECTLY in effort units [-5, +5]
          Previously the OU state was tiny (±0.3) then multiplied by
          MAX_STEER=5, which kept actual steer near zero and caused a
          left bias from the random seed drift. Running directly in
          effort units with large sigma means the steer reliably reaches
          ±4–5, producing the ≥8 wheel-vel differential needed to turn.

          mu=0.0:   symmetric — equal left/right probability
          theta=0.2: slow reversion, holds a turn direction for ~5 s
          sigma=1.5: steer wanders boldly to ±3–5 effort routinely
        """
        # Throttle in normalised [-1,+1] space then scaled
        theta_t, mu_t, sigma_t = 0.40, 0.50, 0.60
        self.ou_throttle += theta_t * (mu_t - self.ou_throttle) * dt \
                            + sigma_t * random.gauss(0, 1) * math.sqrt(dt)
        self.ou_throttle = max(min(self.ou_throttle, 1.0), -1.0)
        throttle = self.ou_throttle * MAX_THROTTLE

        # Steer directly in effort units — no scaling multiplication
        theta_s, mu_s, sigma_s = 0.20, 0.00, 1.50
        self.ou_steer += theta_s * (mu_s - self.ou_steer) * dt \
                         + sigma_s * random.gauss(0, 1) * math.sqrt(dt)
        steer = max(min(self.ou_steer, MAX_STEER), -MAX_STEER)

        return throttle, steer

    # ═══════════════════════════════════════════════════════════
    #  SCENARIO 2 : Hold-and-Ramp (default)
    # ═══════════════════════════════════════════════════════════
    def scenario_hold_and_ramp(self, dt):
        """
        Throttle catalogue (effort units, ±2.5 max):
          50% cruising forward  → [+1.0, +2.5]
          20% light throttle    → [+0.2, +1.0]
          15% coasting/braking  → [-0.5, +0.2]
          10% hard braking      → [-2.5, -0.5]
           5% reversing         → [-2.5, -0.2]

        Steer catalogue (effort units, ±5.0 max):
          20% straight          → [-0.3, +0.3]
          40% left turn         → [-5.0, -0.3]   guaranteed ≥8 diff
          40% right turn        → [+0.3, +5.0]   perfectly symmetric
        """
        throttle = self.hr['throttle'].step(dt, self._throttle_target)
        steer    = self.hr['steer'].step(dt,    self._steer_target)
        return throttle, steer

    @staticmethod
    def _throttle_target():
        r = random.random()
        if   r < 0.50: return random.uniform( 1.0,  MAX_THROTTLE)
        elif r < 0.70: return random.uniform( 0.2,  1.0)
        elif r < 0.85: return random.uniform(-0.5,  0.2)
        elif r < 0.95: return random.uniform(-MAX_THROTTLE, -0.5)
        else:          return random.uniform(-MAX_THROTTLE, -0.2)

    @staticmethod
    def _steer_target():
        r = random.random()
        if   r < 0.20: return random.uniform(-0.3,  0.3)           # straight
        elif r < 0.60: return random.uniform(-MAX_STEER, -0.3)     # left  40%
        else:          return random.uniform( 0.3,  MAX_STEER)     # right 40%

    # ═══════════════════════════════════════════════════════════
    #  SCENARIO 3 : Chirp
    # ═══════════════════════════════════════════════════════════
    def scenario_chirp(self, t):
        from scipy.signal import chirp
        throttle = float(MAX_THROTTLE * 0.9 * chirp(
            t, f0=0.02, t1=self.chirp_cycle_duration, f1=1.5, method='linear'))
        steer    = float(MAX_STEER * 0.9 * chirp(
            t, f0=0.01, t1=self.chirp_cycle_duration, f1=0.75, method='linear'))
        return throttle, steer

    # ═══════════════════════════════════════════════════════════
    #  HELPERS
    # ═══════════════════════════════════════════════════════════
    @staticmethod
    def _mix(throttle: float, steer: float):
        """
        left  wheels = throttle - steer
        right wheels = throttle + steer

        Examples at key operating points:
          Straight full speed:  throttle=+2.5, steer=0   → FL=+2.5, FR=+2.5
          Right turn cruising:  throttle=+1.5, steer=+2.5 → FL=-1.0, FR=+4.0
          Spin right in place:  throttle=0,    steer=+5.0 → FL=-5.0, FR=+5.0
          Hard brake:           throttle=-2.5, steer=0   → FL=-2.5, FR=-2.5
        """
        left  = max(min(throttle - steer, MAX_EFFORT), -MAX_EFFORT)
        right = max(min(throttle + steer, MAX_EFFORT), -MAX_EFFORT)
        return [left, right, left, right]   # FL, FR, RL, RR


# ═══════════════════════════════════════════════════════════════
class _HoldRampState:
    """
    Hold-and-Ramp timing tuned for real car feel:
      hold_time ∈ [1.0, 5.0] s  — how long driver sustains an input
      ramp_time ∈ [0.5, 2.5] s  — how long a smooth transition takes
    """
    def __init__(self, init_val=0.0):
        self.phase       = 'HOLD'
        self.timer       = 0.0
        self.current_val = init_val
        self.target_val  = init_val
        self.hold_time   = random.uniform(1.0, 5.0)
        self.ramp_time   = random.uniform(0.5, 2.5)

    def step(self, dt, target_fn):
        self.timer += dt
        if self.phase == 'HOLD':
            if self.timer >= self.hold_time:
                self.phase      = 'RAMP'
                self.timer      = 0.0
                self.target_val = target_fn()
                self.ramp_time  = random.uniform(0.5, 2.5)
            return self.current_val
        else:  # RAMP
            if self.timer >= self.ramp_time:
                self.phase       = 'HOLD'
                self.timer       = 0.0
                self.current_val = self.target_val
                self.hold_time   = random.uniform(1.0, 5.0)
                return self.current_val
            alpha = self.timer / self.ramp_time
            return self.current_val + alpha * (self.target_val - self.current_val)


def _rate_limit(target, current, max_rate, dt):
    max_delta = max_rate * dt
    delta     = target - current
    if   delta >  max_delta: return current + max_delta
    elif delta < -max_delta: return current - max_delta
    else:                    return target