import cv2

from gui import run


def main():
    cv2.setNumThreads(1)
    run()


if __name__ == "__main__":
    main()
