import cv2
from model import Model
from pathlib import Path
class LiveDetection:
    def __init__(self,camera_index: int=0,cascade_path:Path="./haarcascade_frontalface_default.xml"):
        self.cap=cv2.VideoCapture(camera_index)
        self.cascade=cv2.CascadeClassifier(str(cascade_path))

        self.face_size=(200,200)

    def recognize(self,window_title:str="live detection"):
        model=Model()


        if not model.load_model():
            print("there is no model to load")
            return

        while True:
            status,frame=self.cap.read()

            if not status:
                continue

            gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            faces=self.cascade.detectMultiScale(gray,scaleFactor=1.2,minNeighbors=5)
            for (x,y,w,h) in faces:
                cropped_image=cv2.resize(gray[y:y+h,x:x+w],self.face_size)
                name,confidence=model.predict(cropped_image)

                cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
                cv2.putText(frame,f"{name}: {confidence} ",(x,y-10),cv2.FONT_HERSHEY_PLAIN,1,(255,255,255),2)

            cv2.imshow(window_title,frame)

            if cv2.waitKey(1)== 13:
                break

        self.cap.release()
        cv2.destroyAllWindows()