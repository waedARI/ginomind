"""
SignLanguageTranslator.py
A single-file, practical prototype that combines:
 - Computer Vision (MediaPipe) for hand landmarks
 - Lightweight classification (rule-based + smoothing) for ASL letters
 - NLP: spell-correction using `autocorrect` (fast, offline)
 - (Optional) Translation using Hugging Face transformers (will download model)
 - Text-to-Speech using pyttsx3 (offline)

How it works (high level):
 - Mediapipe extracts 21 landmarks per detected hand.
 - A robust rule-based fingerprint (thumb + 4 fingers) forms a 5-value pattern.
 - Smoothing + debouncing avoids accidental repeats.
 - Recognized letters are buffered into a current sentence.
 - When user pauses (or presses SPACE gesture), the sentence is passed to autocorrect to fix likely typos.
 - Optionally translate to Arabic using a HuggingFace translation model (internet required).
 - Optionally speak the final sentence using pyttsx3.

Requirements (install):
 pip install opencv-python mediapipe numpy autocorrect pyttsx3 transformers sentencepiece torch

Notes:
 - transformers + torch downloads models and requires internet. If not available, translation will be skipped gracefully.
 - This code uses rule-based recognition derived from the project you already have. It's practical and fast for prototypes.

Run:
 python SignLanguageTranslator.py

"""

import cv2
import time
import mediapipe as mp
import numpy as np
from collections import deque

# NLP & TTS imports
from autocorrect import Speller
try:
    import pyttsx3
    TTS_AVAILABLE = True
except Exception:
    TTS_AVAILABLE = False

# Optional translation (will attempt to import and initialize; if fails, we skip)
use_translation = False
try:
    from transformers import pipeline
    use_translation = True
except Exception:
    use_translation = False

# ----------------------- Configuration -----------------------
MAX_HANDS = 1  # single hand ASL-focused. Increase if you want multiple.
DETECTION_CONF = 0.6
TRACKING_CONF = 0.6

# Debounce timing (seconds) between accepting same/any new letter
LETTER_DEBOUNCE = 1.0
WORD_PAUSE_SECONDS = 1.2  # pause to auto-process word

# smoothing buffer for consecutive frames
SMOOTHING_BUFFER = 5

# finger tip landmark ids for mediapipe (kept for reference)
FINGER_TIPS = [4, 8, 12, 16, 20]

# gestures mapping (5-length patterns) - adapt as you like.
# values: 1 -> up/extended, 0 -> folded, -1 -> special (thumb direction)
_RAW_GESTURES = {
    "A": [1, 0, 0, 0, 0],
    "B": [0, 1, 0, 0, 0],
    "C": [0, 0, 1, 0, 0],
    "D": [-1, 0, 0, 0, 1],
    "E": [0, 0, 0, 0, 1],
    "F": [1, 1, 0, 0, 0],
    "G": [0, 1, 1, 0, 0],
    # add more mappings here as you refine and test
}

# convert values to tuples so they are hashable and consistent
GESTURES = {k: tuple(v) for k, v in _RAW_GESTURES.items()}

# add special tokens (as tuples)
GESTURES["SPACE"] = (0, 0, 0, 0, 0)    # fully folded -> space
GESTURES["DELETE"] = (1, 1, 1, 1, 1)   # all open -> delete

# ----------------------- Utilities -----------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

spell = Speller(lang='en')  # autocorrect spell checker (fast, offline)

if TTS_AVAILABLE:
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
else:
    engine = None

# smoothing queue to stabilize predictions (will contain tuples)
recent_patterns = deque(maxlen=SMOOTHING_BUFFER)

# state
last_letter_time = 0.0
buffered_text = ""
last_processed_time = time.time()
last_recognized = ""

# optional lazy-loaded translator
translation_pipeline = None

# ----------------------- Helpers -----------------------

def landmarks_to_pattern(hand_landmarks, frame_shape):
    """Return a 5-value tuple pattern (thumb, index, middle, ring, pinky).

    - thumb: uses x comparisons between tip (4) and ip (2). Returns 1 (extended), 0 (neutral), or -1 (folded / other side).
    - other fingers: compares tip y with pip y (tip id - 2). Returns 1 if extended (tip higher), else 0.

    The final returned value is a tuple of ints and is hashable.
    """
    h, w = frame_shape[:2]
    coords = [(lm.x * w, lm.y * h) for lm in hand_landmarks.landmark]

    pattern = []
    # thumb logic (use horizontal comparison; frame is mirrored so logic assumes frame is flipped)
    thumb_tip_x = coords[4][0]
    thumb_ip_x = coords[2][0]

    if abs(thumb_tip_x - thumb_ip_x) < (w * 0.02):
        # almost same x -> neutral
        pattern.append(0)
    else:
        # if tip is to the left of ip in the flipped frame -> treat as extended (1)
        # this may vary depending on whether you flip the frame earlier; adjust if needed
        pattern.append(1 if thumb_tip_x < thumb_ip_x else -1)

    # other fingers: compare tip y with pip y (smaller y == higher on image)
    for tip_id in (8, 12, 16, 20):
        tip_y = coords[tip_id][1]
        pip_y = coords[tip_id - 2][1]
        pattern.append(1 if tip_y + 5 < pip_y else 0)

    # ensure pattern is length 5 and contains ints
    return tuple(int(x) for x in pattern[:5])


def match_gesture(pattern):
    """Find best-matching gesture key given a pattern. Returns (key, exact_bool).

    Matching strategy:
    - exact match first
    - tolerant match allowing 1 difference
    - returns (None, False) if no reasonable match
    """
    # exact match
    for key, val in GESTURES.items():
        if pattern == val:
            return key, True

    # tolerant match: allow one digit difference
    best_key = None
    best_diffs = 99
    for key, val in GESTURES.items():
        diffs = sum(1 for a, b in zip(pattern, val) if a != b)
        if diffs < best_diffs:
            best_diffs = diffs
            best_key = key

    if best_key is not None and best_diffs <= 1:
        return best_key, False

    return None, False


# ----------------------- Main loop -----------------------

def main():
    global last_letter_time, buffered_text, last_recognized, translation_pipeline

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: cannot open camera")
        return

    # create mediapipe hands detector using context manager for safe cleanup
    with mp_hands.Hands(static_image_mode=False,
                        max_num_hands=MAX_HANDS,
                        min_detection_confidence=DETECTION_CONF,
                        min_tracking_confidence=TRACKING_CONF) as hands_detector:

        prev_time = time.time()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to grab frame")
                    break

                # flip to act like a mirror (useful for user-facing apps)
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # process landmarks
                results = hands_detector.process(rgb)

                gesture_key = None
                exact_match = False

                if results.multi_hand_landmarks:
                    # take first detected hand (single-hand mode)
                    hand_landmarks = results.multi_hand_landmarks[0]
                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                    # compute pattern and append as tuple (hashable)
                    pattern = landmarks_to_pattern(hand_landmarks, frame.shape)
                    recent_patterns.append(pattern)

                    # if we have enough history, compute stabilized (mode)
                    if len(recent_patterns) > 0:
                        stabilized = max(set(recent_patterns), key=recent_patterns.count)
                        gesture_key, exact_match = match_gesture(stabilized)

                        # debug overlays
                        cv2.putText(frame, f"pattern: {stabilized}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                        if gesture_key:
                            cv2.putText(frame, f"match: {gesture_key} ({'exact' if exact_match else 'near'})", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                else:
                    # no hand detected: optionally clear smoothing buffer slowly
                    # we do not clear instantly to allow short occlusions
                    pass

                # Debounce and accept letter if enough time passed
                now = time.time()
                if gesture_key and (now - last_letter_time) > LETTER_DEBOUNCE:
                    last_letter_time = now
                    if gesture_key == 'SPACE':
                        buffered_text += ' '
                        last_recognized = 'SPACE'
                    elif gesture_key == 'DELETE':
                        buffered_text = buffered_text[:-1]
                        last_recognized = 'DELETE'
                    else:
                        buffered_text += gesture_key
                        last_recognized = gesture_key

                # If the user paused for a bit, process the buffered text with NLP
                if buffered_text and (now - last_letter_time) > WORD_PAUSE_SECONDS:
                    words = buffered_text.split()
                    corrected = ' '.join(spell(w) for w in words)

                    translated = None
                    if use_translation and translation_pipeline is None:
                        try:
                            # lazy load translation model (may download)
                            translation_pipeline = pipeline('translation_en_to_ar', model='Helsinki-NLP/opus-mt-en-ar')
                        except Exception as e:
                            translation_pipeline = None

                    if translation_pipeline:
                        try:
                            translated = translation_pipeline(corrected, max_length=512)[0]['translation_text']
                        except Exception:
                            translated = None

                    # speak corrected
                    if engine is not None:
                        try:
                            engine.say(corrected)
                            engine.runAndWait()
                        except Exception:
                            pass

                    # print results and reset buffer
                    if translated:
                        print(f"Raw: {buffered_text} | Corrected: {corrected} | Arabic: {translated}")
                    else:
                        print(f"Raw: {buffered_text} | Corrected: {corrected}")

                    buffered_text = ""

                # overlays
                cv2.putText(frame, f"Out: {buffered_text}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                cv2.putText(frame, f"Last: {last_recognized}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)

                # fps
                curr = time.time()
                fps = int(1.0 / (curr - prev_time)) if (curr - prev_time) > 0 else 0
                prev_time = curr
                cv2.putText(frame, f"FPS: {fps}", (600, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                cv2.imshow('Sign Language Translator (Prototype)', frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):  # ESC or q
                    break

        except Exception as e:
            print('Unexpected error:', e)

        finally:
            cap.release()
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
