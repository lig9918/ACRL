"""
Copyright (C) 2019 NVIDIA Corporation.  All rights reserved.
Licensed under the CC BY-NC-SA 4.0 license (https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode).
"""

import os
from shutil import copyfile
import re
import random
import numpy as np
from sympy.polys.polyconfig import query

# You only need to change this line to your dataset download path
data_path = '/opt/data/private/lg/Vi-ReID/data/LLCM'

# if not os.path.isdir(data_path):
#     print('please change the download_path')
#
# save_path = data_path + '/ir_modify'
# if not os.path.isdir(save_path):
#     os.mkdir(save_path)
#
# ir_train_save_path = data_path + '/ir_modify/bounding_box_train'
# if not os.path.isdir(ir_train_save_path):
#     os.mkdir(ir_train_save_path)
#
# ir_query_save_path = data_path + '/ir_modify/query'
# if not os.path.isdir(ir_query_save_path):
#     os.mkdir(ir_query_save_path)
#
# ir_test_save_path = data_path + '/ir_modify/bounding_box_test'
# if not os.path.isdir(ir_test_save_path):
#     os.mkdir(ir_test_save_path)
#
# train_list = data_path + '/idx/train_nir.txt'
# data_file_list = open(train_list, 'rt').read().splitlines()
# file_image = [s.split(' ')[0] for s in data_file_list]
# file_label = [int(s.split(' ')[1]) for s in data_file_list]
# pattern = re.compile(r'_c(\d+)')
# file_camid = [int(pattern.search(path).group(1)) for path in file_image]
# for image in file_image:
#     name = image.split('/')[-1]
#     dst_path = ir_train_save_path
#     copyfile(data_path + '/' + image, dst_path + '/' + name)
# print("ir_train文件已完成！")


def process_query_llcm(data_path, mode=1, relabel=False):
    if mode == 1:
        cameras = ['test_vis/cam1', 'test_vis/cam2', 'test_vis/cam3', 'test_vis/cam4', 'test_vis/cam5', 'test_vis/cam6',
                   'test_vis/cam7', 'test_vis/cam8', 'test_vis/cam9']
    elif mode == 2:
        cameras = ['test_nir/cam1', 'test_nir/cam2', 'test_nir/cam4', 'test_nir/cam5', 'test_nir/cam6', 'test_nir/cam7',
                   'test_nir/cam8', 'test_nir/cam9']

    file_path = os.path.join(data_path, 'idx/test_id.txt')
    print(file_path)
    files_rgb = []
    files_ir = []

    with open(file_path, 'r') as file:
        ids = file.read().splitlines()
        ids = [int(y) for y in ids[0].split(',')]
        ids = ["%04d" % x for x in ids]

    for id in sorted(ids):
        for cam in cameras:
            img_dir = os.path.join(data_path, cam, id)
            if os.path.isdir(img_dir):
                new_files = sorted([img_dir + '/' + i for i in os.listdir(img_dir)])
                files_ir.extend(new_files)
    query_img = []
    query_id = []
    query_cam = []
    for img_path in files_ir:
        camid, pid = int(img_path.split('cam')[1][0]), int(img_path.split('cam')[1][2:6])
        query_img.append(img_path)
        query_id.append(pid)
        query_cam.append(camid)
    return query_img, np.array(query_id), np.array(query_cam)


def process_gallery_llcm(data_path, mode=1, trial=0, relabel=False):
    random.seed(trial)

    if mode == 1:
        cameras = ['test_vis/cam1', 'test_vis/cam2', 'test_vis/cam3', 'test_vis/cam4', 'test_vis/cam5', 'test_vis/cam6',
                   'test_vis/cam7', 'test_vis/cam8', 'test_vis/cam9']
    elif mode == 2:
        cameras = ['test_nir/cam1', 'test_nir/cam2', 'test_nir/cam4', 'test_nir/cam5', 'test_nir/cam6', 'test_nir/cam7',
                   'test_nir/cam8', 'test_nir/cam9']

    file_path = os.path.join(data_path, 'idx/test_id.txt')
    files_rgb = []
    with open(file_path, 'r') as file:
        ids = file.read().splitlines()
        ids = [int(y) for y in ids[0].split(',')]
        ids = ["%04d" % x for x in ids]

    for id in sorted(ids):
        for cam in cameras:
            img_dir = os.path.join(data_path, cam, id)
            if os.path.isdir(img_dir):
                new_files = sorted([img_dir + '/' + i for i in os.listdir(img_dir)])
                files_rgb.append(random.choice(new_files))
    gall_img = []
    gall_id = []
    gall_cam = []
    for img_path in files_rgb:
        camid, pid = int(img_path.split('cam')[1][0]), int(img_path.split('cam')[1][2:6])
        gall_img.append(img_path)
        gall_id.append(pid)
        gall_cam.append(camid)
    return gall_img, np.array(gall_id), np.array(gall_cam)



# query_image,query_id,query_cam = process_query_llcm(data_path, mode=2, relabel=False)
# for idx, image in enumerate(query_image):
#     name = os.path.basename(image)  # 修复：用os.path.basename提取文件名，跨系统兼容
#     dst_full_path = os.path.join(ir_query_save_path, name)  # 修复：用os.path.join拼接目标路径
#
#     # 避免文件覆盖
#     if os.path.exists(dst_full_path):
#         print(f"文件已存在，跳过：{dst_full_path}")
#         continue
#
#     # 拷贝文件
#     copyfile(image, dst_full_path)
#     if idx % 100 == 0:  # 每拷贝100张打印进度
#         print(f"已拷贝{idx + 1}/{len(query_image)}张图像")
#
# # 修复：去掉重复print
# print(f"ir_query文件已完成！共拷贝{len(query_image)}张图像，保存路径：{ir_query_save_path}")
#
# gallary_image,gallary_id,gallary_cam = process_gallery_llcm(data_path, mode=2, trial=0, relabel=False)
# for idx, image in enumerate(gallary_image):
#     name = os.path.basename(image)  # 修复：用os.path.basename提取文件名，跨系统兼容
#     dst_full_path = os.path.join(ir_test_save_path, name)  # 修复：用os.path.join拼接目标路径
#
#     # 避免文件覆盖
#     if os.path.exists(dst_full_path):
#         print(f"文件已存在，跳过：{dst_full_path}")
#         continue
#
#     # 拷贝文件
#     copyfile(image, dst_full_path)
#     if idx % 100 == 0:  # 每拷贝100张打印进度
#         print(f"已拷贝{idx + 1}/{len(gallary_image)}张图像")
#
# # 修复：去掉重复print
# print(f"ir_query文件已完成！共拷贝{len(gallary_image)}张图像，保存路径：{ir_test_save_path}")



#---------------------------------rgb------------------------------------------------

save_path = data_path + '/rgb_modify'
if not os.path.isdir(save_path):
    os.mkdir(save_path)

rgb_train_save_path = data_path + '/rgb_modify/bounding_box_train'
if not os.path.isdir(rgb_train_save_path):
    os.mkdir(rgb_train_save_path)

rgb_query_save_path = data_path + '/rgb_modify/query'
if not os.path.isdir(rgb_query_save_path):
    os.mkdir(rgb_query_save_path)

rgb_test_save_path = data_path + '/rgb_modify/bounding_box_test'
if not os.path.isdir(rgb_test_save_path):
    os.mkdir(rgb_test_save_path)
train_list = data_path + '/idx/train_vis.txt'
data_file_list = open(train_list, 'rt').read().splitlines()
file_image = [s.split(' ')[0] for s in data_file_list]
file_label = [int(s.split(' ')[1]) for s in data_file_list]
pattern = re.compile(r'_c(\d+)')
file_camid = [int(pattern.search(path).group(1)) for path in file_image]
for image in file_image:
    name = image.split('/')[-1]
    dst_path = rgb_train_save_path
    copyfile(data_path + '/' + image, dst_path + '/' + name)
print("rgb_train文件已完成！")


query_image,query_id,query_cam = process_query_llcm(data_path, mode=1, relabel=False)
for idx, image in enumerate(query_image):
    name = os.path.basename(image)  # 修复：用os.path.basename提取文件名，跨系统兼容
    dst_full_path = os.path.join(rgb_query_save_path, name)  # 修复：用os.path.join拼接目标路径

    # 避免文件覆盖
    if os.path.exists(dst_full_path):
        print(f"文件已存在，跳过：{dst_full_path}")
        continue

    # 拷贝文件
    copyfile(image, dst_full_path)
    if idx % 100 == 0:  # 每拷贝100张打印进度
        print(f"已拷贝{idx + 1}/{len(query_image)}张图像")

# 修复：去掉重复print
print(f"rgb_query文件已完成！共拷贝{len(query_image)}张图像，保存路径：{rgb_query_save_path}")

gallary_image,gallary_id,gallary_cam = process_gallery_llcm(data_path, mode=1, trial=0, relabel=False)
for idx, image in enumerate(gallary_image):
    name = os.path.basename(image)  # 修复：用os.path.basename提取文件名，跨系统兼容
    dst_full_path = os.path.join(rgb_test_save_path, name)  # 修复：用os.path.join拼接目标路径

    # 避免文件覆盖
    if os.path.exists(dst_full_path):
        print(f"文件已存在，跳过：{dst_full_path}")
        continue

    # 拷贝文件
    copyfile(image, dst_full_path)
    if idx % 100 == 0:  # 每拷贝100张打印进度
        print(f"已拷贝{idx + 1}/{len(gallary_image)}张图像")

# 修复：去掉重复print
print(f"rgb_query文件已完成！共拷贝{len(gallary_image)}张图像，保存路径：{rgb_test_save_path}")



















