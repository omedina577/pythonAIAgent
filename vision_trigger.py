"""Desktop vision trigger: activates Q&A when a face is detected."""

import time
import cv2

from main import listen_for_question, process_query, run_agent_loop

def run_vision_mode() -> None:
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Cannot access webcam. Switching to normal agent mode.")
            run_agent_loop()
            return

        print("Vision mode activated.")
        face_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        cooldown = 5
        last_trigger = 0.0
        printed_wait = False

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Frame read failed; exiting.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

            if not printed_wait:
                print("[Vision system running... Waiting for face]")
                printed_wait = True

            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            cv2.imshow("Face Detection", frame)

            if len(faces) > 0 and (time.time() - last_trigger) > cooldown:
                print("Face confirmed. Asking for query...")
                last_trigger = time.time()
                q = listen_for_question()
                if not q or q.lower() in {"stop", "exit", "quit"}:
                    print("Exiting vision assistant.")
                    break
                process_query(q, speak=True)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()

    except ImportError:
        print("OpenCV not installed. Running normal agent mode.")
        run_agent_loop()
