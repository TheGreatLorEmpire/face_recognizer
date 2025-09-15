from capture import Caputre
from model import Model
from live_detection import LiveDetection


def main():
    while True:
        print('press [c] to capture')
        print('press [t] to train ')
        print('press [l] to live detection')
        print('press [q] to quit')

        choice=input(' choose your option ').lower()
        if choice in ("c","capture"):
            username=input("enter your username ")
            Caputre().run(username)

        elif choice in ("t","train"):
            Model().train()

        elif choice in ("l","live_detection"):
            LiveDetection().recognize()

        elif choice in ("q","quit"):
            break

        else:
            print("invalid choice")

if __name__ == '__main__':
    main()
