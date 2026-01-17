import cv2
import mediapipe as mp
import time
import math

# ==========================================
# 1. THE MATH (OneEuroFilter Class)
# ==========================================
class OneEuroFilter:
    def __init__(self, t0, x0, dx0=0.0, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        """
        min_cutoff: Lower = smoother but laggier. (Start at 0.05)
        beta: Higher = more responsive but more jitter. (Start at 0.5)
        """
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev = float(x0)
        self.dx_prev = float(dx0)
        self.t_prev = float(t0)

    def smoothing_factor(self, t_e, cutoff):
        r = 2 * math.pi * cutoff * t_e
        return r / (r + 1)

    def exponential_smoothing(self, a, x, x_prev):
        return a * x + (1 - a) * x_prev

    def __call__(self, t, x):
        t_e = t - self.t_prev
        
        # Avoid division by zero if time doesn't change
        if t_e <= 0: return self.x_prev
        
        a_d = self.smoothing_factor(t_e, self.d_cutoff)
        dx = (x - self.x_prev) / t_e
        dx_hat = self.exponential_smoothing(a_d, dx, self.dx_prev)
        
        # The magic: Cutoff frequency changes based on speed
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self.smoothing_factor(t_e, cutoff)
        
        x_hat = self.exponential_smoothing(a, x, self.x_prev)
        
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        return x_hat

# ==========================================
# 2. SETUP
# ==========================================
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

# Initialize Filters (one for X, one for Y)
# TWEAK THESE VALUES TO CHANGE THE "FEEL"
# min_cutoff=0.05 -> Very heavy smoothing for slow movements (precision)
# beta=1.0 -> Very responsive for fast movements
filter_x = OneEuroFilter(time.time(), 0.5, min_cutoff=0.05, beta=1.0)
filter_y = OneEuroFilter(time.time(), 0.5, min_cutoff=0.05, beta=1.0)

print("Red Dot = Raw Jittery Input")
print("Green Dot = Smooth Filtered Output")

# ==========================================
# 3. LOOP
# ==========================================
while cap.isOpened():
    success, image = cap.read()
    if not success: continue

    # Flip and convert
    image = cv2.flip(image, 1)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Inference
    results = hands.process(image_rgb)
    
    t = time.time()
    h, w, c = image.shape

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        
        # 1. Get Raw Data (Index Tip - Landmark 8)
        raw_x_norm = hand_landmarks.landmark[8].x
        raw_y_norm = hand_landmarks.landmark[8].y
        
        # 2. Apply Filter
        smooth_x_norm = filter_x(t, raw_x_norm)
        smooth_y_norm = filter_y(t, raw_y_norm)
        
        # 3. Convert to Screen Pixels
        # Raw (Red)
        raw_px = (int(raw_x_norm * w), int(raw_y_norm * h))
        # Smooth (Green)
        smooth_px = (int(smooth_x_norm * w), int(smooth_y_norm * h))
        
        # 4. Draw Visuals
        # Draw Skeleton
        mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        
        # Draw Raw Input (Red - Small)
        cv2.circle(image, raw_px, 8, (0, 0, 255), -1) 
        
        # Draw Smooth Output (Green - Big)
        cv2.circle(image, smooth_px, 15, (0, 255, 0), -1)
        
        # Draw line connecting them to visualize the lag/correction
        cv2.line(image, raw_px, smooth_px, (255, 255, 255), 2)

    cv2.imshow('Smoothing Test', image)
    
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()