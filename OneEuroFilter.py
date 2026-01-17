import cv2
import mediapipe as mp
import time
import math

class OneEuroFilter:
    #cutoff values Here
    def __init__(self, t0, x0, dx0=0.0, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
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
        if t_e <= 0: return self.x_prev
        a_d = self.smoothing_factor(t_e, self.d_cutoff)
        dx = (x - self.x_prev) / t_e
        dx_hat = self.exponential_smoothing(a_d, dx, self.dx_prev)
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self.smoothing_factor(t_e, cutoff)
        x_hat = self.exponential_smoothing(a, x, self.x_prev)
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        return x_hat

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

filter_x = OneEuroFilter(time.time(), 0.5, min_cutoff=0.05, beta=1.0)
filter_y = OneEuroFilter(time.time(), 0.5, min_cutoff=0.05, beta=1.0)

while cap.isOpened():
    success, image = cap.read()
    if not success: continue

    image = cv2.flip(image, 1)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)
    
    t = time.time()
    h, w, c = image.shape

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        
        raw_x = hand_landmarks.landmark[8].x
        raw_y = hand_landmarks.landmark[8].y
        
        smooth_x = filter_x(t, raw_x)
        smooth_y = filter_y(t, raw_y)
        
        raw_px = (int(raw_x * w), int(raw_y * h))
        smooth_px = (int(smooth_x * w), int(smooth_y * h))
        
        mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        cv2.circle(image, raw_px, 5, (0, 0, 255), -1) 
        cv2.circle(image, smooth_px, 15, (0, 255, 0), -1)
        cv2.line(image, raw_px, smooth_px, (255, 255, 255), 1)

    cv2.imshow('Filter Output', image)
    
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

#running part

cap.release()
cv2.destroyAllWindows()