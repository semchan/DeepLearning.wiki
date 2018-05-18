python: img to video
#! /usr/bin/env python

#coding=utf-8







import os

import cv2



img_root = '/home/embedded/object_detection/darknet/scripts/VOCdevkit/VOC2017/JPEGImages/'

fps = 24



fourcc = cv2.VideoWriter_fourcc(*'MJPG')

videoWriter = cv2.VideoWriter('saveVideo.avi',fourcc,fps,(2048,1024))



import os



g = os.walk(img_root)

for path,d,filelist in g:  

    for filename in filelist:

        if filename.endswith('jpg'):

            print (os.path.join(path, filename))

            frame = cv2.imread(os.path.join(path, filename))	

            videoWriter.write(frame)

    videoWriter.release()

'''   



fourcc = cv2.VideoWriter_fourcc(*'MJPG')

video_writer = cv2.VideoWriter(save_name, fourcc, fps, (1920, 1080))

    # no glob, need number-index increasing

imgs = glob.glob(os.path.join(imgs_dir, '*.png'))



for i in range(len(imgs)):

    imgname = os.path.join(imgs_dir, 'core-{:02d}.png'.format(i))

    frame = cv2.imread(imgname)

    video_writer.write(frame)



video_writer.release()

'''



./darknet detector demo ./cfg/voc.data ./cfg/yolov3-voc_custom.cfg ./results/yolov3-voc_custom_400.weights saveVideo.mp4

yolo on tensorflow:

https://github.com/gliese581gg/YOLO_tensorflow






