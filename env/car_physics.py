import math
from dataclasses import dataclass

@dataclass
class F1Car:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    speed: float = 0.0
    steer_angle: float = 0.0
    slip_ratio: float = 0.0

    wheelbase: float = 3.6
    max_steer: float = 0.45
    steer_rate: float = 3.5
    max_accel: float = 14.0
    max_brake: float = 35.0
    drag_coeff: float = 0.0019
    rolling_drag: float = 0.4
    base_grip: float = 18.0
    downforce_coeff: float = 0.0025

    def reset(self, x: float = 0.0, y: float = 0.0, yaw: float = 0.0) -> None:
        self.x = x
        self.y = y
        self.yaw = yaw
        self.speed = 0.0
        self.steer_angle = 0.0
        self.slip_ratio = 0.0

    def step(self, steer_input: float, throttle_input: float, dt: float = 0.05) -> None:
        #1. Aksiyonları 1,-1 aralığına sınırla
        steer_input = max(-1.0, min(1.0, steer_input))
        throttle_input = max(-1.0, min(1.0, throttle_input))

        #2. Direksiyonu hedef açıya yumuşakça yaklaştır
        target_steer = steer_input * self.max_steer
        max_delta = self.steer_rate * dt
        diff = target_steer - self.steer_angle
        self.steer_angle += max(-max_delta, min(max_delta, diff))

        #3. Ileri ivme(Gaz/Fren-Hava direnci)
        if throttle_input >0.0:
            accel = throttle_input * self.max_accel
        else:
            accel = throttle_input * self.max_brake
        
        aero_drag = self.drag_coeff * (self.speed**2)
        self.speed = max(0.0, self.speed + (accel - aero_drag - self.rolling_drag) * dt)

        #4. Yanal tutuş, Grip + Downforce ve Understeer hesabı
        curvature = math.tan(self.steer_angle) / self.wheelbase
        req_lat_accel = (self.speed **2) * abs(curvature)
        max_lat_accel = self.base_grip + self.downforce_coeff * (self.speed **2)

        grip_usage = req_lat_accel / max_lat_accel if max_lat_accel > 0 else 0.0
        self.slip_ratio = min(grip_usage, 2.0)

        if grip_usage > 1.0:
            curvature /= grip_usage
            scrub_loss = 4.0 * (grip_usage - 1.0) * dt
            self.speed = max(0.0, self.speed - scrub_loss)

        #5. Yön (yaw) ve konum (x,y) güncellemesi
        self.yaw += self.speed * curvature *dt
        self.yaw = (self.yaw + math.pi) % (2.0 * math.pi) - math.pi

        self.x += self.speed * math.cos(self.yaw) * dt
        self.y += self.speed * math.sin(self.yaw) * dt

if __name__ == "__main__":
    for test_speed in [20.0, 70.0]:
        car = F1Car(speed=test_speed)
        for _ in range(5):
            car.step(steer_input=0.3, throttle_input=0.0)
        print(
            f"Giris Hizi: {test_speed * 3.6:5.1f} km/s | "
            f"Donulen Aci: {math.degrees(car.yaw):5.2f} derece | "
            f"Tutus Orani (slip_ratio): {car.slip_ratio:.2f}"
        )
    