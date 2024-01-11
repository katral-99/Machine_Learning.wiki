# Training code
import cv2
import face_recognition

#Load reference images
imgSheku = face_recognition.load_image_file('ImagesBasic/Sheku k.jpg')\
imgSheku = cv2.cvtColor(imgSheku, cv2.COLOR_BGR2RGB)\
imgVinayak = face_recognition.load_image_file('ImagesBasic/Vinayak c.jpg')\
imgVinayak = cv2.cvtColor(imgVinayak, cv2.COLOR_BGR2RGB)\
imgAkash = face_recognition.load_image_file('ImagesBasic/Akash b.jpg')
imgAkash = cv2.cvtColor(imgAkash, cv2.COLOR_BGR2RGB)\
imgSumit = face_recognition.load_image_file('ImagesBasic/Sumit d.jpg')\
imgSumit = cv2.cvtColor(imgSumit, cv2.COLOR_BGR2RGB)\
imgDarshan = face_recognition.load_image_file('ImagesBasic/Darshan g.jpg')\
imgDarshan = cv2.cvtColor(imgDarshan, cv2.COLOR_BGR2RGB)\
imgBrunda = face_recognition.load_image_file('ImagesBasic/Brunda G.jpg')\
imgBrunda = cv2.cvtColor(imgDarshan, cv2.COLOR_BGR2RGB)\
imgParvati = face_recognition.load_image_file('ImagesBasic/Parvati H.jpg')\
imgParvati = cv2.cvtColor(imgDarshan, cv2.COLOR_BGR2RGB)\

#Load test image\
imgTest = face_recognition.load_image_file("C:\\Users\\katra\\PycharmProjects\\ANC\\imagesAttendance\\Sheku k.jpg")\
imgTest = cv2.cvtColor(imgTest, cv2.COLOR_BGR2RGB)\

#Face encoding for reference images\
faceLocSheku = face_recognition.face_locations(imgSheku)[0]\
encodeSheku = face_recognition.face_encodings(imgSheku)[0]\
cv2.rectangle(imgSheku, (faceLocSheku[3], faceLocSheku[0]), (faceLocSheku[1], faceLocSheku[2]), (255, 0, 255), 2)\

#Face encoding for test image\
faceLocTest = face_recognition.face_locations(imgTest)[0]\
encodeTest = face_recognition.face_encodings(imgTest)[0]\
cv2.rectangle(imgTest, (faceLocTest[3], faceLocTest[0]), (faceLocTest[1], faceLocTest[2]), (255, 0, 255), 2)\

#Compare faces\
results = face_recognition.compare_faces([encodeSheku], encodeTest)\
faceDis = face_recognition.face_distance([encodeSheku], encodeTest)\
print(results, faceDis)\
cv2.putText(imgTest, f'{results} {round(faceDis[0], 2)}', (50, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255), 2)\

#Display images\
cv2.imshow('Sheku k', imgSheku)\
cv2.imshow('Sheku test', imgTest)\
cv2.imshow('Vinayak c', imgVinayak)\
cv2.imshow('Vinayak test', imgTest)\
cv2.imshow('Akash b', imgAkash)\
cv2.imshow('Akash test', imgTest)\
cv2.imshow('Sumit d', imgSumit)\
cv2.imshow('Sumit test', imgTest)\
cv2.imshow('Darshan g', imgDarshan)\
cv2.imshow('Darshan test', imgTest)\
cv2.imshow('Brunda G', imgDarshan)\
cv2.imshow('Brunda test', imgTest)\
cv2.imshow('Parvati H', imgDarshan)\
cv2.imshow('Parvati test', imgTest)\

cv2.waitKey(0)\



# Main code
import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime

path = 'ImagesAttendance'
images = []
classNames = []
myList = os.listdir(path)
print(myList)
for cl in myList:
    curImg = cv2.imread(f'{path}/{cl}')
    images.append(curImg)
    classNames.append(os.path.splitext(cl)[0])
print(classNames)

def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(img)[0]
        encodeList.append(encode)
    return encodeList

def markAttendance(name):
    with open('Attendance.csv', 'r+') as f:
        myDataList = f.readlines()
        nameList = []
        for line in myDataList:
            entry = line.split(',')
            nameList.append(entry[0])
        if name not in nameList:
            now = datetime.now()
            dtString = now.strftime('%H:%M:%S')
            f.writelines(f'\nName,Time\n{name},{dtString}')

encodeListKnown = findEncodings(images)
print('Encoding Complete')

cap = cv2.VideoCapture(0)

total_faces = 0
correct_predictions = 0

while True:
    success, img = cap.read()
    imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

    #Use the CNN model for face recognition
    facesCurFrame = face_recognition.face_locations(imgS, model='cnn')
    encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
        total_faces += 1
        matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
        matchIndex = np.argmin(faceDis)

        if matches[matchIndex]:
            correct_predictions += 1

            name = classNames[matchIndex].upper()
            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.rectangle(img, (x1, y2 - 35), (x2, y2), (0, 255, 0), cv2.FILLED)
            cv2.putText(img, f'{name}', (x1 + 6, y2 - 6), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)
            markAttendance(name)

    cv2.imshow('Webcam', img)

    #Break the loop and release the camera when 'q' key is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

#Release the camera
cap.release()
cv2.destroyAllWindows()

#Print final accuracy
final_accuracy = (correct_predictions / total_faces) * 100
print(f'Total Faces: {total_faces}')
print(f'Correct Predictions: {correct_predictions}')
print(f'Final Accuracy: {final_accuracy:.2f}%')

