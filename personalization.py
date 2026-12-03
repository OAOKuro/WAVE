# personalization.py
import math

class PersonalizationEngine:
    def __init__(self):
        self.active = False
        self.scales = []
        self.speeds = []
        self.prev_wrist = None
        self.prev_time = None

    def start(self):
        self.active = True
        self.scales.clear()
        self.speeds.clear()
        self.prev_wrist = None
        print("Personalization started. Swipe 5 times.")

    def process(self, landmarks, current_time):
        if not self.active or not landmarks:
            return

        # 1. Hand Size (Wrist to Middle Finger MCP)
        wrist = landmarks.landmark[0]
        middle = landmarks.landmark[9]
        scale = math.hypot(middle.x - wrist.x, middle.y - wrist.y)
        self.scales.append(scale)

        # 2. Swipe Speed
        curr_wrist = (wrist.x, wrist.y)
        if self.prev_wrist and self.prev_time:
            dt = current_time - self.prev_time
            if dt > 0:
                dx = curr_wrist[0] - self.prev_wrist[0]
                dy = curr_wrist[1] - self.prev_wrist[1]
                self.speeds.append(math.hypot(dx, dy) / dt)
        
        self.prev_wrist = curr_wrist
        self.prev_time = current_time

    def finish(self):
        self.active = False
        if len(self.scales) > 10:
            avg_scale = sum(self.scales) / len(self.scales)
            avg_speed = sum(self.speeds) / len(self.speeds) if self.speeds else 0.05
            return {"user_hand_scale": avg_scale, "user_swipe_speed": avg_speed}
        return None