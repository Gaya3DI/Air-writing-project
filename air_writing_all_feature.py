import cv2
import mediapipe as mp
import numpy as np
import math

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

canvas = None
prev_x, prev_y = 0, 0
smooth_x, smooth_y = 0, 0

cap = cv2.VideoCapture(0)

SMOOTHING = 7   # Higher = smoother but slower

def distance(p1, p2):
    return math.hypot(p2[0]-p1[0], p2[1]-p1[1])

with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as hands:

    while True:
        success, img = cap.read()
        if not success:
            continue

        img = cv2.flip(img, 1)

        if canvas is None:
            canvas = np.zeros_like(img)

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                mp_draw.draw_landmarks(img, hand_landmarks,
                                       mp_hands.HAND_CONNECTIONS)

                h, w, _ = img.shape

                thumb = (int(hand_landmarks.landmark[4].x*w),
                         int(hand_landmarks.landmark[4].y*h))

                index = (int(hand_landmarks.landmark[8].x*w),
                         int(hand_landmarks.landmark[8].y*h))

                middle = (int(hand_landmarks.landmark[12].x*w),
                          int(hand_landmarks.landmark[12].y*h))

                thumb_index = distance(thumb, index)
                index_middle = distance(index, middle)

                # -------- SMOOTH MOVEMENT --------
                smooth_x = prev_x + (index[0] - prev_x) / SMOOTHING
                smooth_y = prev_y + (index[1] - prev_y) / SMOOTHING

                smooth_point = (int(smooth_x), int(smooth_y))

                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = index

                # ✍ Writing
                if thumb_index < 40:
                    cv2.line(canvas, (prev_x, prev_y), smooth_point,
                             (0,0,255), 5)

                # 🧽 Erasing
                elif index_middle < 40:
                    cv2.line(canvas, (prev_x, prev_y), smooth_point,
                             (0,0,0), 40)

                prev_x, prev_y = smooth_point

        else:
            prev_x, prev_y = 0,0

        # Merge canvas
        img_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, img_inv = cv2.threshold(img_gray, 50,255, cv2.THRESH_BINARY_INV)
        img_inv = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)

        img = cv2.bitwise_and(img,img_inv)
        img = cv2.bitwise_or(img,canvas)

        cv2.imshow("Smooth Air Writing", img)

        key = cv2.waitKey(1)

        if key == ord('c'):
            canvas = np.zeros_like(img)

        elif key == 27:
            break

cap.release()
cv2.destroyAllWindows()
