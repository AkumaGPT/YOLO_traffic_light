# yolo to identify pre-trained images with a box and tell me what it is
from ultralytics import YOLO
# eyes, hand and paintbrush that will show the picture and draw the boxes around the image(car)
import cv2
import time


# choose from diff versions(nano, small or medium) based on size, speed and smartness
models = ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt"]
videos = 'test_videos/tr_day1.mp4'  # change to any of the videos here

result_table = []

for model_name in models:
    print(f"="*20, "Testing", model_name, "="*20)

    # trigger each of the models to start seeing everything
    model = YOLO(model_name)
    # open the video, play it and capture one pic frame by frame
    capture = cv2.VideoCapture(videos)

    frame_count = 0  # try to get all the pictures viewed
    detection_count = 0  # to get all the pictures detected
    # to track unique vehicles: by id to avoid duplicates
    unique_vehicle_ids_for_model = set()
    start_time = time.time()

    while capture.isOpened():  # keep viewing/detecting until final view/detect
        # ret(true/false), frame(actual picture), capture.read()(helps to flip to next frame)
        ret, frame = capture.read()
        if not ret:
            break

        # look at only 2=car, 3=motorcycle, 5=bus, 7=truck and ignore everything else, Verbose for less talk from YOLO
        # .track to get unique ids, persist for previous id rememberance(for vehicle tracking)
        results = model.track(
            frame, classes=[2, 3, 5, 7], persist=True, verbose=False)

        # length of boxes around the first picture
        # check if tracking ids exist in the result of current frame
        if results[0].boxes.id is not None:
            # extract unique ids and convert the results to a list
            track_ids = results[0].boxes.id.int().cpu().tolist()
            # add all detected items to set(unique ids storage)
            unique_vehicle_ids_for_model.update(track_ids)

        # Visualization
        # returns the frame with boxes, ids, and labels drawn
        annotated_frame = results[0].plot()
        # open live video window
        cv2.imshow(f"Tracking: {model_name}", annotated_frame)

        # wait 1mls to check if i pressed any key(q), &xFF to look at last 8 bits to avoid windows bug, ordq - did i press q?
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        detection_count += len(results[0].boxes)
        frame_count += 1  # under frame which is inside this loop to get the count of frames

        if frame_count >= 100:  # test first 100 phrames for fast testing and to avoid slow testing due to large no of frame counts
            break

    end_time = time.time()
    cv2.destroyAllWindows()  # close the visualization window when the loop finishes

    total_unique_count = len(unique_vehicle_ids_for_model)
    if frame_count > 0:
        fps = frame_count / (end_time - start_time)
        avg_detections = detection_count / frame_count
    else:
        fps = 0
        avg_detections = 0

    print(f"No of detections: {detection_count}")
    print(f"No of frames: {frame_count}")
    print(f"Total Unique vehicles seen: {total_unique_count}")
    print(f"Average detection per frame: {avg_detections:.2f}")
    print(f"FPS: {fps:.2f}")

    result_table.append({'Model': model_name,
                        'Video': videos,
                         'Total Unique vehicles seen': total_unique_count,
                         'No of detections': detection_count,
                         'No of frames': frame_count,
                         'FPS': round(fps, 2),
                         'Average Detections': round(avg_detections, 2)
                         })

    # to avoid computer from holding the video file, file locked error and messy/buggy code
    capture.release()
