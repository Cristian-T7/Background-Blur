import matplotlib.pyplot as plt
import numpy as np
import cv2 as cv
import time

cap = cv.VideoCapture(0)
cap.set(cv.CAP_PROP_FRAME_WIDTH, 1024)

tracker = cv.TrackerMIL_create()

start = time.time()
count, frame_count = 0,0
print('Press any key to select ROI')


while True:
    ok, frame = cap.read()
    cv.imshow("Select ROI", frame)
    k = cv.waitKey(1)
    if k != -1:
        break

bbox = cv.selectROI("Select ROI",frame, False)
tracker.init(frame, bbox)
ok, bbox = tracker.update(frame)
cv.destroyAllWindows()

bKernel = np.ones((3, 3)) / 9.0
freq = np.zeros((frame.shape[:-1]),dtype=np.int16)
blurToF=False
while(True):
    count+=1

    ok, frame = cap.read()
    if not ok:
        break

    ok, bbox = tracker.update(frame)
    if ok:
        # Tracking success
        p1 = (int(bbox[0]), int(bbox[1]))
        p2 = (int(bbox[0] + bbox[2]), int(bbox[1] + bbox[3]))
        #cv.rectangle(frame, p1, p2, (255,0,0), 2, 1)
        #print(bbox)
        #print(p1,p2)
        # count 
        freq[p1[1]:p2[1], p1[0]:p2[0]] += 1 

        #if k == ord('b'):
        if blurToF:
            blurred = cv.GaussianBlur(frame, (31,31), 0)
            blurred[p1[1]:p2[1], p1[0]:p2[0]] = frame[p1[1]:p2[1], p1[0]:p2[0]]
            frame = blurred
        else:
            cv.rectangle(frame, p1, p2, (255,0,0), 2, 1)

        winBbox = frame[p1[1]:p2[1], p1[0]:p2[0]]
        cv.imshow("ROI ", winBbox)

    else :
        # Tracking failure
        cv.putText(frame, "Tracking failure detected", (10,80), cv.FONT_HERSHEY_SIMPLEX, 0.75,(0,0,255),2)

    cv.imshow("Tracking", frame)
    
    k = cv.waitKey(1)

    if k == ord('b'):
        blurToF = not blurToF
    if k == ord('q'):
        break

elapsed_time = time.time()-start
print('Capture speed: {:.2f} frames per second'.format(count/elapsed_time))
cap.release()

# freq
if count > 0:
    fraction = freq / count
else:
    fraction = freq.astype(np.float32)

plt.imshow(fraction, cmap='hot')  
plt.title('heatmap of ROI')  
plt.colorbar()  
plt.axis('off')  
plt.show()  


print('Press any key to end program')
cv.waitKey(0)
cv.destroyAllWindows()
