#!/usr/bin/env python
"""
data_preprocess.py is in order to preprocess image data of cm buffer detection.


By default it configures and runs the Caffe reference ImageNet model.
"""


imgaug_root='/home/'
import os
import sys
import imgaug as ia
from imgaug import augmenters as iaa
from scipy import misc, ndimage
from skimage import transform,data,io
import numpy as np
from PIL import Image
import random
sys.path.insert(0,imgaug_root)
work_root = os.path.dirname(__file__)
workpd_dir=os.path.join(work_root,"/train/")
dirtest=0
def main():

    #workpd_crop()
    #workpd_fliprlud()
    #workpd_sapepp()
    #workpd_sharpen()
    
def workpd_crop():

    for i in range(2):
        img_data,img_name=load_Img('%d' %i)
        # crop images from each side by 0 to 224px (randomly chosen)
        img_num = len(img_name)
        for j in range(img_num): 
            count=1
            crop_size=468
            for num in range(0,99):
                               
                right_crop=random.randint(0, 468)
                left_crop=crop_size-right_crop
                
                seq = iaa.Crop(px=(0,right_crop,0,left_crop) , keep_size=False,sample_independently=False)           
                images_aug = seq.augment_image(img_data[j])
                misc.imsave(workpd_dir+"%d_crop/%s_crop%04d.jpg"%(i,img_name[j],count,),images_aug )
                count=count+1
    print("Training dataset crops done.")  

def workpd_fliprlud():

    for i in range(2):
        img_data,img_name=load_Img('%d' %i)
        
        img_num = len(img_name)
        for j in range(img_num):
            
            if j<img_num/2:
                seq = iaa.Fliplr(1.0)           
                images_aug = seq.augment_image(img_data[j])
                misc.imsave(workpd_dir+"%d_fliplrud/%s_fliplr.jpg"%(i,img_name[j],),images_aug )
            else:
                seq = iaa.Flipud(1.0)
                images_aug = seq.augment_image(img_data[j])
                misc.imsave(workpd_dir+"%d_fliplrud/%s_flipud.jpg"%(i,img_name[j],),images_aug )
   
    print("Training dataset flip done.")

def workpd_sapepp():

    for i in range(2):
        img_data,img_name=load_Img('%d' %i)
        
        img_num = len(img_name)
        for j in range(img_num):
            if j<img_num/3:
                seq = iaa.Salt(p=0.15)           
                images_aug = seq.augment_image(img_data[j])
                misc.imsave(workpd_dir+"%d_sapepp/%s_salt.jpg"%(i,img_name[j],),images_aug )
            elif img_num/3 < j < img_num/3*2:
                seq = iaa.Pepper(p=0.2)
                images_aug = seq.augment_image(img_data[j])
                misc.imsave(workpd_dir+"%d_sapepp/%s_pepper.jpg"%(i,img_name[j],),images_aug )
            else:
                seq = iaa.SaltAndPepper(p=0.1)
                images_aug = seq.augment_image(img_data[j])
                misc.imsave(workpd_dir+"%d_sapepp/%s_sapepp.jpg"%(i,img_name[j],),images_aug )
   
    print("Training dataset add salt and pepper noise done.")


def workpd_sharpen():

    for i in range(2):
        img_data,img_name=load_Img('%d' %i)
        
        img_num = len(img_name)
        for j in range(img_num):
            if j<img_num/3:
                seq = iaa.Sharpen(alpha=1, lightness=0.5)           
                
                
            elif img_num/3 < j < img_num/3*2:
                seq = iaa.Sharpen(alpha=1, lightness=1.0)
                
               
            else:
                seq = iaa.Sharpen(alpha=1, lightness=1.5)
            images_aug = seq.augment_image(img_data[j])
            misc.imsave(workpd_dir+"%d_sharpen/%s_sharpen.jpg"%(i,img_name[j],),images_aug )
   
    print("Training dataset sharpened done.")
'''
def workpd_rotate():

    for i in range(2):
        img_data,img_name=load_Img('%d' %i)
        
        img_num = len(img_name)
        for j in range(img_num): 
             if j<img_num/2:
                rotate_angle=random.randint(0, 180)         
                               
             else:
                rotate_angle=random.randint(-180,0)

             seq = iaa.Affine(rotate=rotate_angle) 
             images_aug = seq.augment_image(img_data[j])
             misc.imsave(workpd_dir+"%d_rotate/%s_rotate.jpg"%(i,img_name[j],),images_aug )
    print("Training dataset rotates done.") 
'''
def load_Img(imgFoldName):
    
    '''
    Load the image files form the folder
    input:
    imgName:the name of the folder

    output:
    data:the data of the dataset

    '''
    
    imgslist = os.listdir(workpd_dir+imgFoldName)
    imgsName = imgslist
    imgNum = len(imgslist)  
    data = np.empty((imgNum,32,32),dtype="uint8")   
    for i in range (imgNum):
        img = Image.open(workpd_dir+imgFoldName+"/"+imgslist[i])     
        imgs_name_split=imgslist[i].split('.') 
        imgsName[i]=imgs_name_split[0]
        arr = np.asarray(img,dtype="uint8")
        data[i,:,:] = arr
        
    return data,imgsName





if __name__ == "__main__":
    main()











#!/usr/bin/env python

import xml.etree.ElementTree as ET 
import pickle
import  os
from os import getcwd
import numpy as np
from PIL import Image
import cv2

import imgaug as ia 
from imgaug import augmenters as iaa

ia.seed(1)

def read_xml_annotation(root,image_id):
    in_file = open(os.path.join(root,image_id))
    tree = ET.parse(in_file)
    root = tree.getroot()

    bndbox = root.find('object').find('bndbox')

    xmin = int(bndbox.find('xmin').text)
    xmax = int(bndbox.find('xmax').text)
    ymin = int(bndbox.find('ymin').text)
    ymax = int(bndbox.find('ymax').text)

    return (xmin, ymin, xmax, ymax)

def change_xml_annotation(root, image_id, new_target):
    
    new_xmin = new_target[0]
    new_ymin = new_target[1]
    new_xmax = new_target[2]
    new_ymax = new_target[3]

    in_file = open(os.path.join(root, str(image_id)+'.xml'))
    tree = ET.parse(in_file)
    xmlroot = tree.getroot() 
    object = xmlroot.find('object')
    bndbox = object.find('bndbox')
    xmin = bndbox.find('xmin')
    xmin.text = str(new_xmin)
    ymin = bndbox.find('ymin')
    ymin.text = str(new_ymin)
    xmax = bndbox.find('xmax')
    xmax.text = str(new_xmax)
    ymax = bndbox.find('ymax')
    ymax.text = str(new_ymax)
    tree.write(os.path.join(root,str(image_id)+"_aug"+'.xml'))





if __name__ == "__main__":

    cmd = os.getcwd()
    image_id = "bndbox"
    img = Image.open(os.path.join(cmd, str(image_id)+'.jpg'))
    img = np.array(img)

    bndbox = read_xml_annotation(cmd, str(image_id)+'.xml')

    bbs = ia.BoundingBoxesOnImage([
       ia.BoundingBox(x1=bndbox[0], y1=bndbox[1], x2=bndbox[2], y2=bndbox[3])
    ], shape=img.shape)
    seq = iaa.Sequential([
    iaa.Flipud(0.5), # vertically flip 20% of all images
       iaa.Multiply((1.2, 1.5)), # change brightness, doesn't affect BBs
       iaa.Affine(
           translate_px={"x": 10, "y": 10},
           scale=(0.8, 0.95),
           rotate=(-10,10)
        ) # translate by 40/60px on x/y axis, and scale to 50-70%, affects BBs
    ])
    seq_det = seq.to_deterministic()
    image_aug = seq_det.augment_images([img])[0]
    bbs_aug = seq_det.augment_bounding_boxes([bbs])[0]

    before  = bbs.bounding_boxes[0]
    after = bbs_aug.bounding_boxes[0]
    print("BB : (%.4f, %.4f, %.4f, %.4f) -> (%.4f, %.4f, %.4f, %.4f)" % (
        before.x1, before.y1, before.x2, before.y2,
        after.x1, after.y1, after.x2, after.y2))

    image_before = bbs.draw_on_image(img, thickness=2)
    image_after = bbs_aug.draw_on_image(image_aug, thickness=2)
    Image.fromarray(image_before).save("before.jpg")
    Image.fromarray(image_after).save('after.jpg')

    new_bndbox = []
    new_bndbox.append(int(bbs_aug.bounding_boxes[0].x1))
    new_bndbox.append(int(bbs_aug.bounding_boxes[0].y1))
    new_bndbox.append(int(bbs_aug.bounding_boxes[0].x2))
    new_bndbox.append(int(bbs_aug.bounding_boxes[0].y2))
    
    change_xml_annotation(cmd, image_id, new_bndbox)






#!/usr/bin/env python
"""
data_preprocess.py is in order to preprocess image data of cm buffer detection.


By default it configures and runs the Caffe reference ImageNet model.
"""



img_path_src="./JPEGImages/"
img_path_dst="./IMGS_OUT/"
import glob as gb 
import cv2
import os
from skimage import data, exposure, img_as_float
import matplotlib.pyplot as plt
from scipy import misc, ndimage
import imgaug as ia
from imgaug import augmenters as iaa

def main():
    fliprlud_imgs(img_path_src,img_path_dst)
    prin_imgs(img_path_dst,img_path_dst)   
    # sharpen_imgs(img_path_dst,img_path_dst)
    # sapepp_imgs(img_path_dst,img_path_dst)


def prin_imgs(src_path,dst_path): 
    # path_temp = gb.glob("/home/sem/VOC2017/JPEGImages/*.jpg")  
    # for path in path_temp:
    #     print(path)
    #     img = cv2.imread(path)
    #     cv2.imshow('img',img)
    #     cv2.waitKey(1000)
    filelist = os.listdir(src_path)
    total_num = len(filelist)
    i = 0
    for item in filelist:
        if item.endswith('.jpg'):
            print(item)
            src = os.path.join(os.path.abspath(src_path), item)
            dst = os.path.join(os.path.abspath(dst_path), 'gamma'+item)
            img = cv2.imread(src,0)
            gam2= exposure.adjust_gamma(img, 0.5)
            cv2.imwrite(dst,gam2)
            print 'converting %s to %s ...' % (src,dst)
            i = i + 1
    print 'total %d to rename & converted %d jpgs' % (total_num, i)


def fliprlud_imgs(src_path,dst_path):
    filelist = os.listdir(src_path)
    total_num = len(filelist)
    i = 0
    for item in filelist:
        if item.endswith('.jpg'):
            #print(item)
            src = os.path.join(os.path.abspath(src_path), item)
            # dst = os.path.join(os.path.abspath(dst_path), str(i) + '.jpg')
            dst1 = os.path.join(os.path.abspath(dst_path), 'fliplr'+item)
            img = cv2.imread(src,0)
            seq = iaa.Fliplr(1.0)           
            img_fliplr = seq.augment_image(img)
            cv2.imwrite(dst1,img_fliplr)
            print 'converting %s to %s ...' % (src,dst1)

            dst2 = os.path.join(os.path.abspath(dst_path), 'flipud'+item)
            seq = iaa.Flipud(1.0)
            img_flipud = seq.augment_image(img)
            cv2.imwrite(dst2,img_flipud)
            # misc.imsave(workpd_dir+"%d_fliplrud/%s_fliplr.jpg"%(i,img_name[j],),images_aug )
            print 'converting %s to %s ...' % (src,dst2)
            i = i + 1
    print 'total %d to rename & converted %d jpgs' % (total_num, i)

def sharpen_imgs(src_path,dst_path):
    filelist = os.listdir(src_path)
    total_num = len(filelist)
    i = 0
    for item in filelist:
        if item.endswith('.jpg'):
            #print(item)
            src = os.path.join(os.path.abspath(src_path), item)
            # dst = os.path.join(os.path.abspath(dst_path), str(i) + '.jpg')
            dst1 = os.path.join(os.path.abspath(dst_path), 'sharpen05'+item)
            img = cv2.imread(src,0)
            seq = iaa.Sharpen(alpha=1, lightness=0.5)           
            img_fliplr = seq.augment_image(img)
            cv2.imwrite(dst1,img_fliplr)
            print 'converting %s to %s ...' % (src,dst1)

            dst2 = os.path.join(os.path.abspath(dst_path), 'sharpen15'+item)
            seq = iaa.Sharpen(alpha=1, lightness=1.5)
            img_flipud = seq.augment_image(img)
            cv2.imwrite(dst2,img_flipud)
            # misc.imsave(workpd_dir+"%d_fliplrud/%s_fliplr.jpg"%(i,img_name[j],),images_aug )
            print 'converting %s to %s ...' % (src,dst2)
            i = i + 1
    print 'total %d to rename & converted %d jpgs' % (total_num, i)

def sapepp_imgs(src_path,dst_path):
    filelist = os.listdir(src_path)
    total_num = len(filelist)
    i = 0
    for item in filelist:
        if item.endswith('.jpg'):
            # #print(item)
            src = os.path.join(os.path.abspath(src_path), item)
            # # dst = os.path.join(os.path.abspath(dst_path), str(i) + '.jpg')
            dst1 = os.path.join(os.path.abspath(dst_path), 'Salt'+item)
            img = cv2.imread(src,0)
            # seq = iaa.Salt(p=0.05)           
            # img_fliplr = seq.augment_image(img)
            # cv2.imwrite(dst1,img_fliplr)
            # print 'converting %s to %s ...' % (src,dst1)

            # dst2 = os.path.join(os.path.abspath(dst_path), 'Pepper'+item)
            # seq = iaa.Pepper(p=0.005)
            # img_flipud = seq.augment_image(img)
            # cv2.imwrite(dst2,img_flipud)
            # # misc.imsave(workpd_dir+"%d_fliplrud/%s_fliplr.jpg"%(i,img_name[j],),images_aug )
            # print 'converting %s to %s ...' % (src,dst2)

            dst3 = os.path.join(os.path.abspath(dst_path), 'SaltAndPepper'+item)
            seq = iaa.SaltAndPepper(p=0.005)
            img_flipud = seq.augment_image(img)
            cv2.imwrite(dst3,img_flipud)
            # misc.imsave(workpd_dir+"%d_fliplrud/%s_fliplr.jpg"%(i,img_name[j],),images_aug )
            print 'converting %s to %s ...' % (src,dst3)

            i = i + 1
    print 'total %d to rename & converted %d jpgs' % (total_num, i)


if __name__ == "__main__":
    main()








#!/usr/bin/env python
"""
data_preprocess.py is in order to preprocess image data of cm buffer detection.


By default it configures and runs the Caffe reference ImageNet model.
"""



img_path_src="/home/embedded/UF/img_bounding/VOC2017/JPEGImages/"
img_path_dst="/home/embedded/UF/img_bounding/VOC2017/JPEGImages_Out"
xml_src_path="/home/embedded/UF/img_bounding/VOC2017/Annotations"
xml_dst_path="/home/embedded/UF/img_bounding/VOC2017/Annotations_Out"

import pickle
import os
import cv2
import numpy as np
import imgaug as ia
import glob as gb 
import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET 

from os import getcwd
from PIL import Image
from scipy import misc, ndimage
from imgaug import augmenters as iaa
from skimage import data, exposure, img_as_float


ia.seed(1)

def main():
    #adjust_gamma_imgs(img_path_src,img_path_dst) 
    #fliprlud_imgs(img_path_src,img_path_dst)

    fliprlud_imgs_with_bndbox(img_path_src,img_path_dst,xml_src_path,xml_dst_path)
      
    # sharpen_imgs(img_path_dst,img_path_dst)
    # sapepp_imgs(img_path_dst,img_path_dst)


def adjust_gamma_imgs(src_path,dst_path): 
    filelist = os.listdir(src_path)
    total_num = len(filelist)
    i = 0
    for item in filelist:
        if item.endswith('.jpg'):
            print(item)
            src = os.path.join(os.path.abspath(src_path), item)
            dst = os.path.join(os.path.abspath(dst_path), 'gamma'+item)
            img = cv2.imread(src,0)
            gam2= exposure.adjust_gamma(img, 0.5)
            cv2.imwrite(dst,gam2)
            print 'converting %s to %s ...' % (src,dst)
            i = i + 1
    print 'total %d to rename & converted %d jpgs' % (total_num, i)

def fliprlud_imgs(src_path,dst_path):
    filelist = os.listdir(src_path)
    total_num = len(filelist)
    i = 0
    for item in filelist:
        if item.endswith('.jpg'):
            #print(item)
            src = os.path.join(os.path.abspath(src_path), item)
            # dst = os.path.join(os.path.abspath(dst_path), str(i) + '.jpg')
            dst1 = os.path.join(os.path.abspath(dst_path), 'fliplr'+item)
            img = cv2.imread(src,0)
            seq = iaa.Fliplr(1.0)           
            img_fliplr = seq.augment_image(img)
            cv2.imwrite(dst1,img_fliplr)
            print 'converting %s to %s ...' % (src,dst1)

            dst2 = os.path.join(os.path.abspath(dst_path), 'flipud'+item)
            seq = iaa.Flipud(1.0)
            img_flipud = seq.augment_image(img)
            cv2.imwrite(dst2,img_flipud)
            # misc.imsave(workpd_dir+"%d_fliplrud/%s_fliplr.jpg"%(i,img_name[j],),images_aug )
            print 'converting %s to %s ...' % (src,dst2)
            i = i + 1
    print 'total %d to rename & converted %d jpgs' % (total_num, i)

def sharpen_imgs(src_path,dst_path):
    filelist = os.listdir(src_path)
    total_num = len(filelist)
    i = 0
    for item in filelist:
        if item.endswith('.jpg'):
            #print(item)
            src = os.path.join(os.path.abspath(src_path), item)
            # dst = os.path.join(os.path.abspath(dst_path), str(i) + '.jpg')
            dst1 = os.path.join(os.path.abspath(dst_path), 'sharpen05'+item)
            img = cv2.imread(src,0)
            seq = iaa.Sharpen(alpha=1, lightness=0.5)           
            img_fliplr = seq.augment_image(img)
            cv2.imwrite(dst1,img_fliplr)
            print 'converting %s to %s ...' % (src,dst1)

            dst2 = os.path.join(os.path.abspath(dst_path), 'sharpen15'+item)
            seq = iaa.Sharpen(alpha=1, lightness=1.5)
            img_flipud = seq.augment_image(img)
            cv2.imwrite(dst2,img_flipud)
            # misc.imsave(workpd_dir+"%d_fliplrud/%s_fliplr.jpg"%(i,img_name[j],),images_aug )
            print 'converting %s to %s ...' % (src,dst2)
            i = i + 1
    print 'total %d to rename & converted %d jpgs' % (total_num, i)

def sapepp_imgs(src_path,dst_path):
    filelist = os.listdir(src_path)
    total_num = len(filelist)
    i = 0
    for item in filelist:
        if item.endswith('.jpg'):
            # #print(item)
            src = os.path.join(os.path.abspath(src_path), item)
            # # dst = os.path.join(os.path.abspath(dst_path), str(i) + '.jpg')
            dst1 = os.path.join(os.path.abspath(dst_path), 'Salt'+item)
            img = cv2.imread(src,0)
            # seq = iaa.Salt(p=0.05)           
            # img_fliplr = seq.augment_image(img)
            # cv2.imwrite(dst1,img_fliplr)
            # print 'converting %s to %s ...' % (src,dst1)

            # dst2 = os.path.join(os.path.abspath(dst_path), 'Pepper'+item)
            # seq = iaa.Pepper(p=0.005)
            # img_flipud = seq.augment_image(img)
            # cv2.imwrite(dst2,img_flipud)
            # # misc.imsave(workpd_dir+"%d_fliplrud/%s_fliplr.jpg"%(i,img_name[j],),images_aug )
            # print 'converting %s to %s ...' % (src,dst2)

            dst3 = os.path.join(os.path.abspath(dst_path), 'SaltAndPepper'+item)
            seq = iaa.SaltAndPepper(p=0.005)
            img_flipud = seq.augment_image(img)
            cv2.imwrite(dst3,img_flipud)
            # misc.imsave(workpd_dir+"%d_fliplrud/%s_fliplr.jpg"%(i,img_name[j],),images_aug )
            print 'converting %s to %s ...' % (src,dst3)

            i = i + 1
    print 'total %d to rename & converted %d jpgs' % (total_num, i)





def adjust_gamma_xml(src_path,dst_path):
    filelist = os.listdir(src_path)
    total_num = len(filelist)
    i = 0
    for item in filelist:
        if item.endswith('.xml'):
            print(item)
            src = os.path.join(os.path.abspath(src_path), item)
            in_file = open(src)
            tree = ET.parse(in_file)
            dst = os.path.join(os.path.abspath(dst_path), 'gamma'+item)
            img = cv2.imread(src,0)
            gam2= exposure.adjust_gamma(img, 0.5)
            cv2.imwrite(dst,gam2)
            print 'converting %s to %s ...' % (src,dst)
            i = i + 1
    print 'total %d to rename & converted %d jpgs' % (total_num, i)

def read_xml_annotation(root,image_id):
    in_file = open(os.path.join(root,image_id))
    tree = ET.parse(in_file)
    root = tree.getroot()
    bndboxlist = []
    for obj in root.findall('object'):
        bndbox = obj.find('bndbox')
        item = []
        xmin = int(bndbox.find('xmin').text)
        item.append(xmin)
        xmax = int(bndbox.find('xmax').text)
        item.append(xmax)
        ymin = int(bndbox.find('ymin').text)
        item.append(ymin)
        ymax = int(bndbox.find('ymax').text)
        item.append(ymax)
        bndboxlist.append(item)
    return bndboxlist


def write_xml_annotation(root, image_id, bndboxlist):
    in_file = open(os.path.join(root, str(image_id)+'.xml'))
    tree = ET.parse(in_file)
    xmlroot = tree.getroot() 
    object = xmlroot.find('object')
    bndbox = object.find('bndbox')

    root = tree.getroot()

    bndboxlist = []

    i = 0
    for obj in root.findall('object'):
        bndbox = obj.find('bndbox')
        xmin = bndbox.find('xmin')
        xmin.text = str(new_target[i][0])
        ymin = bndbox.find('ymin')
        ymin.text = str(new_target[i][1])
        xmax = bndbox.find('xmax')
        xmax.text = str(new_target[i][2])
        ymax = bndbox.find('ymax')
        ymax.text = str(new_target[i][3])
        i = i+1

    tree.write(os.path.join(root,str(image_id)+'.xml'))        




# def fliprlud_imgs_with_bndbox(src_path,dst_path,xml_src_path,xml_dst_path):
#     filelist = os.listdir(src_path)
#     total_num = len(filelist)
#     i = 0
#     for item in filelist:
#         if item.endswith('.jpg'):
#             src = os.path.join(os.path.abspath(src_path), item)
#             dst1 = os.path.join(os.path.abspath(dst_path), 'fliplr'+item+'.jpg')            
#             img = cv2.imread(src,0)

#             bndbox = read_xml_annotation(xml_src_path, 'fliplr'+item+'.xml')
#             seq = iaa.Fliplr(1.0)           
#             img_fliplr = seq.augment_image(img)
#             cv2.imwrite(dst1,img_fliplr)
#             print 'converting %s to %s ...' % (src,dst1)


#             ia_bdbox=[]
#             for box in bndbox:
#                 ia_bdbox.append(ia.BoundingBox(x1=box[0], y1=box[2], x2=box[1], y2=box[3]))
#             bbs = ia.BoundingBoxesOnImage(ia_bdbox,shape=img.shape)
#             seq_det = seq.to_deterministic()
#             image_aug = seq_det.augment_images([img])[0]
#             bbs_aug = seq_det.augment_bounding_boxes([bbs])[0]
#             before  = bbs.bounding_boxes
#             after = bbs_aug.bounding_boxes

#             for bbs_bndbox in before:
#                 ibndbox = []
#                 ibndbox.append(int(bbs_bndbox.x1))
#                 ibndbox.append(int(bbs_bndbox.y1))
#                 ibndbox.append(int(bbs_bndbox.x2))
#                 ibndbox.append(int(bbs_bndbox.y2))
#                 print ibndbox

#             for bbs_bndbox in after:
#                 ibndbox = []
#                 ibndbox.append(int(bbs_bndbox.x1))
#                 ibndbox.append(int(bbs_bndbox.y1))
#                 ibndbox.append(int(bbs_bndbox.x2))
#                 ibndbox.append(int(bbs_bndbox.y2))
#                 print ibndbox   

#             write_xml_annotation(xml_dst_path, 'fliplr'+item, after)


#             dst2 = os.path.join(os.path.abspath(dst_path), 'flipud'+item)
#             seq = iaa.Flipud(1.0)
#             img_flipud = seq.augment_image(img)
#             cv2.imwrite(dst2,img_flipud)
#             print 'converting %s to %s ...' % (src,dst2)
#             i = i + 1
#     print 'total %d to rename & converted %d jpgs' % (total_num, i)

if __name__ == "__main__":
    main()










