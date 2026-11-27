
import cv2
import os
video_folder = os.path.join(os.path.dirname(__file__), "dataset", "raw", "hello")
for file in os.listdir(video_folder):
    if file.endswith(".mp4"):
        path = os.path.join(video_folder, file)

        video = cv2.VideoCapture(path)

        if video.isOpened():
            print(file, "is working!")
            print("Total frames:", int(video.get(cv2.CAP_PROP_FRAME_COUNT)))
        else:
            print(file, "could not be opened!")

        video.release()
