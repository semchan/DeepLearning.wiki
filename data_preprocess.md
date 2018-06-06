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
workpd_dir=os.path.join(work_root,"CM_Buffer_detection_data/train/")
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
