from tensorflow.keras.applications.resnet50 import ResNet50,preprocess_input
from tensorflow.keras.preprocessing import image
import cv2
import pandas as pd
import numpy as np
import os
from scipy import spatial
from tqdm import tqdm
from PIL import Image
from pathlib import Path
import json

def split_and_save_patch(image_path, patch_size, coordinates, save_dir):
    image = cv2.imread(image_path)
    for i, coord in enumerate(coordinates):
        x, y = coord
        patch = image[y:y+patch_size[1], x:x+patch_size[0]]
        save_path = os.path.join(save_dir, f'patch_{i}.png')
        cv2.imwrite(save_path, patch)

def RNet50(img_path):
    model = ResNet50(weights='imagenet', include_top=False)
    img_path = img_path
    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    feature = model.predict(x)
    return feature
def read_json(json_file):
    with open(json_file, 'r') as f:
        data = json.load(f)
    return data
def image_crop(image_path , save_path , coord ,scale ,platform,crop_size=50,target_size=224,verbose=False):
    if platform == "10X":
        image = cv2.imread(image_path)
    else:
        image = image_path
    if image.dtype == np.float32 or image.dtype == np.float64:
        image = (image * 255).astype(np.uint8)
    img_pillow = Image.fromarray(image)
    tile_names = []
    col = list()
    row = list()

    with tqdm(total=len(coord),
              desc="Tiling image",
              bar_format="{l_bar}{bar} [ time left: {remaining} ]") as pbar:
        for gene_name, imagerow, imagecol in zip(coord["barcode"], coord["imagerow"], coord["imagecol"]):
            imagecol,imagerow = imagecol * scale,imagerow * scale
            col.append(imagecol)
            row.append(imagerow)
            imagerow_down = imagerow - crop_size / 2
            imagerow_up = imagerow + crop_size / 2
            imagecol_left = imagecol - crop_size / 2
            imagecol_right = imagecol + crop_size / 2
            tile = img_pillow.crop(
                (imagecol_left, imagerow_down, imagecol_right, imagerow_up))
            tile.thumbnail((target_size, target_size), Image.Resampling.LANCZOS)  #####
            tile.resize((target_size, target_size))  ######
            tile_name = str(gene_name) + "-" + str(crop_size)
            out_tile = Path(save_path) / (tile_name + ".png")
            tile_names.append(str(out_tile))
            if verbose:
                print(
                    "generate tile at location ({}, {})".format(
                        str(imagecol), str(imagerow)))
            tile.save(out_tile, "PNG")
            pbar.update(1)

def compute_HDST_image_similarity(image_path, patch_size, save_dir,coord_path):
    if coord_path.endswith('.tsv'):
        coord = pd.read_csv(coord_path,sep="\t")
        coord = coord.loc[:,~coord.columns.str.contains("Unname")]
    elif coord_path.endswith('.csv'):
        coord = pd.read_csv(coord_path, sep=",")
        coord = coord.loc[:, ~coord.columns.str.contains("Unname")]
    else:
        raise ValueError("Unsupported file format. Only .tsv and .csv files are supported.")
    coord = coord.astype(int)
    coord_x_y = []
    for i in range(len(coord)):
        coord_x_y.append(list(coord.iloc[i]))
    split_and_save_patch(image_path, patch_size, coord_x_y, save_dir)
    cos = np.zeros([len(coord), len(coord)])
    rho = np.zeros([len(coord), len(coord)])
    feature = [[]]
    for i in tqdm(range(len(coord)), desc="Add image feature"):
        ig_1 = RNet50(save_dir + f'patch_{i}.png')
        img_1 = ig_1.flatten()
        feature.append(img_1)
    fea = pd.DataFrame(feature)
    fea = fea.dropna()
    cos_part = []
    rho_part = []
    for i in tqdm(range(len(fea)), desc="Computing image similarity"):
        ig_1 = fea.iloc[i]
        img_1 = np.array(ig_1)
        for j in range(len(fea)):
            if i <= j:
                ig_2 = fea.iloc[j]
                img_2 = np.array(ig_2)
                person = np.corrcoef((img_1, img_2))
                person = person.flatten()
                rho_part.append(person[1])
                rho[i][j] = rho[j][i] = person[1]
                cos_sim = 1 - spatial.distance.cosine(img_1, img_2)
                cos_part.append(cos_sim)
                cos[i][j] = cos[j][i] = cos_sim
    return rho, cos

def compute_10X_image_similarity(image_path,save_path,coord_path,scale_path,crop_size=50):
    if coord_path.endswith('.tsv'):
        coord = pd.read_csv(coord_path, sep="\t")
        coord.columns = ["barcode","in_tissue", "row", "col", "imagerow", "imagecol"]
        coord = coord.loc[:, ~coord.columns.str.contains("Unname")]
        coord = coord[coord['in_tissue'] == 1]
    elif coord_path.endswith('.csv'):
        coord = pd.read_csv(coord_path, sep=",")
        coord.columns = ["barcode", "in_tissue", "row", "col", "imagerow", "imagecol"]
        coord = coord.loc[:, ~coord.columns.str.contains("Unname")]
        coord = coord[coord['in_tissue'] == 1]
    else:
        raise ValueError("Unsupported file format. Only .tsv and .csv files are supported.")
    scale_file = read_json(scale_path)
    if "hires" in image_path:
        scale = scale_file["tissue_hires_scalef"]
    elif "lowres" in image_path:
        scale = scale_file["tissue_lowres_scalef"]
    else:
        scale = 1
    image_crop(image_path, save_path, coord, scale,platform="10X")
    print(coord)
    coord_row_col = coord[['imagerow', 'imagecol']].astype(float)
    print(coord_row_col)
    coord_x_y = []
    for i in range(len(coord_row_col)):
        coord_x_y.append(list(coord_row_col.iloc[i]))
    cos = np.zeros([len(coord_row_col), len(coord_row_col)])
    rho = np.zeros([len(coord_row_col), len(coord_row_col)])
    feature = [[]]
    for i in tqdm(range(len(coord)), desc="Add image feature"):
        ig_1 = RNet50(save_path + str(coord["barcode"].iloc[i]) + "-" + str(crop_size) +f'.png')
        img_1 = ig_1.flatten()
        feature.append(img_1)
    fea = pd.DataFrame(feature)
    fea = fea.dropna()
    cos_part = []
    rho_part = []
    for i in tqdm(range(len(fea)), desc="Computing image similarity"):
        ig_1 = fea.iloc[i]
        img_1 = np.array(ig_1)
        for j in range(len(fea)):
            if i <= j:
                ig_2 = fea.iloc[j]
                img_2 = np.array(ig_2)
                person = np.corrcoef((img_1, img_2))
                person = person.flatten()
                rho_part.append(person[1])
                rho[i][j] = rho[j][i] = person[1]
                cos_sim = 1 - spatial.distance.cosine(img_1, img_2)
                cos_part.append(cos_sim)
                cos[i][j] = cos[j][i] = cos_sim
    return rho, cos

def compute_slideseq_image_similarity(save_path,coord_path,scale=None,background_color = "white",crop_size=50):
    if coord_path.endswith('.tsv'):
        coord = pd.read_csv(coord_path, sep="\t")
        coord = coord.loc[:, ~coord.columns.str.contains("Unname")]
    elif coord_path.endswith('.csv'):
        coord = pd.read_csv(coord_path, sep=",")
        coord = coord.loc[:, ~coord.columns.str.contains("Unname")]
    else:
        raise ValueError("Unsupported file format. Only .tsv and .csv files are supported.")
    coord.columns = ["barcode","imagerow","imagecol"]
    if scale == None:
        max_coor = np.max(coord[["imagerow","imagecol"]].values)
        scale = 2000 / max_coor
    max_size = np.max([coord["imagerow"].max(), coord["imagecol"].max()])
    max_size = int(max_size + 0.1 * max_size)

    if background_color == "black":
        image = Image.new("RGBA", (max_size, max_size), (0, 0, 0, 0))
    else:
        image = Image.new("RGBA", (max_size, max_size), (255, 255, 255, 255))
    imgarr = np.array(image)
    image_crop(imgarr, save_path, coord, scale,platform="slideseq")
    coord_row_col = coord[["imagerow","imagecol"]].astype(float)
    coord_x_y = []
    for i in range(len(coord_row_col)):
        coord_x_y.append(list(coord_row_col.iloc[i]))
    cos = np.zeros([len(coord_row_col), len(coord_row_col)])
    rho = np.zeros([len(coord_row_col), len(coord_row_col)])
    feature = [[]]
    for i in tqdm(range(len(coord)), desc="Add image feature"):
        ig_1 = RNet50(save_path + str(coord["barcode"].iloc[i]) + "-" + str(crop_size) +f'.png')
        img_1 = ig_1.flatten()
        feature.append(img_1)
    fea = pd.DataFrame(feature)
    fea = fea.dropna()
    cos_part = []
    rho_part = []
    for i in tqdm(range(len(fea)), desc="Computing image similarity"):
        ig_1 = fea.iloc[i]
        img_1 = np.array(ig_1)
        for j in range(len(fea)):
            if i <= j:
                ig_2 = fea.iloc[j]
                img_2 = np.array(ig_2)
                person = np.corrcoef((img_1, img_2))
                person = person.flatten()
                rho_part.append(person[1])
                rho[i][j] = rho[j][i] = person[1]
                cos_sim = 1 - spatial.distance.cosine(img_1, img_2)
                cos_part.append(cos_sim)
                cos[i][j] = cos[j][i] = cos_sim
    return rho, cos
def compute_merfish_image_similarity(save_path,coord_path,scale=None,background_color = "white",crop_size=50):
    if coord_path.endswith('.tsv'):
        coord = pd.read_csv(coord_path, sep="\t")
        coord = coord.loc[:, ~coord.columns.str.contains("Unname")]
    elif coord_path.endswith('.csv'):
        coord = pd.read_csv(coord_path, sep=",")
        coord = coord.loc[:, ~coord.columns.str.contains("Unname")]
    else:
        raise ValueError("Unsupported file format. Only .tsv and .csv files are supported.")
    coord.columns = ["barcode","imagerow","imagecol","cell_class","cluster_ID"]
    print(coord)
    if scale == None:
        max_coor = np.max(coord[["imagerow","imagecol"]].values)
        scale = 2000 / max_coor
    max_size = np.max([coord["imagerow"].max(), coord["imagecol"].max()])
    max_size = int(max_size + 0.1 * max_size)

    if background_color == "black":
        image = Image.new("RGB", (max_size, max_size), (0, 0, 0, 0))
    else:
        image = Image.new("RGB", (max_size, max_size), (255, 255, 255, 255))
    imgarr = np.array(image)
    image_crop(imgarr, save_path, coord, scale,platform="merfish")
    coord_row_col = coord[["imagerow","imagecol"]].astype(float)
    coord_x_y = []
    for i in range(len(coord_row_col)):
        coord_x_y.append(list(coord_row_col.iloc[i]))
    cos = np.zeros([len(coord_row_col), len(coord_row_col)])
    rho = np.zeros([len(coord_row_col), len(coord_row_col)])
    feature = [[]]
    for i in tqdm(range(len(coord)), desc="Add image feature"):
        ig_1 = RNet50(save_path + str(coord["barcode"].iloc[i]) + "-" + str(crop_size) +f'.png')
        img_1 = ig_1.flatten()
        feature.append(img_1)
    fea = pd.DataFrame(feature)
    fea = fea.dropna()
    cos_part = []
    rho_part = []
    for i in tqdm(range(len(fea)), desc="Computing image similarity"):
        ig_1 = fea.iloc[i]
        img_1 = np.array(ig_1)
        for j in range(len(fea)):
            if i <= j:
                ig_2 = fea.iloc[j]
                img_2 = np.array(ig_2)
                person = np.corrcoef((img_1, img_2))
                person = person.flatten()
                rho_part.append(person[1])
                rho[i][j] = rho[j][i] = person[1]
                cos_sim = 1 - spatial.distance.cosine(img_1, img_2)
                cos_part.append(cos_sim)
                cos[i][j] = cos[j][i] = cos_sim
    return rho, cos
def compute_image_similarity(save_path,coord_path,platform,image_path = None,scale_path = None):
    if platform == "HDST":
        patch_size = (64,64)
        rho,cos = compute_HDST_image_similarity(image_path,patch_size,save_path,coord_path)
        return rho
    elif platform == "10X":
        rho, cos = compute_10X_image_similarity(image_path, save_path, coord_path,scale_path)
        return rho
    elif platform in ("sildeseq", "slideseq"):
        rho, cos = compute_slideseq_image_similarity(save_path, coord_path)
        return rho
    elif platform == "merfish":
        rho, cos = compute_merfish_image_similarity(save_path, coord_path)
        return rho
    else:
        raise ValueError("Unsupported platfrom.Only 'HDST','10X','slideseq','merfish'")
