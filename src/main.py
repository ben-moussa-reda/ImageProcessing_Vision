import tkinter as tk
from tkinter import ttk, filedialog
import cv2
import time
import numpy as np
from ttkthemes import ThemedTk
from PIL import Image, ImageTk
import matplotlib.pyplot as plt

# Variable globale pour stocker l'image originale
original_img = None

# Fonction pour charger une image
def load_image():
    global original_img
    file_path = filedialog.askopenfilename(title="Choisir une image", filetypes=[("Image files", "*.jpg;*.jpeg;*.png;*.bmp")])
    if file_path:
        original_img = cv2.imread(file_path)
        show_image(original_img, 'original')

# Fonction pour afficher une image dans l'interface
def show_image(img, image_type):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    img_tk = ImageTk.PhotoImage(img_pil)

    if image_type == 'original':
        original_panel.config(image=img_tk)
        original_panel.image = img_tk
    elif image_type == 'processed':
        processed_panel.config(image=img_tk)
        processed_panel.image = img_tk

# Fonction pour afficher les histogrammes d'une image RGB sous forme de barres
def show_histograms_rgb(img):
    colors = ('b', 'g', 'r')
    plt.figure(figsize=(10, 4))
    for i, color in enumerate(colors):
        hist = cv2.calcHist([img], [i], None, [256], [0, 256])
        plt.bar(np.arange(256), hist[:, 0], color=color, alpha=0.6)
    plt.title("Histogramme RGB (Barres)")
    plt.xlabel('Intensité')
    plt.ylabel('Nombre de pixels')
    plt.xlim([0, 256])
    plt.show()
0000
# Fonction pour afficher l'histogramme de la luminance sous forme de barres
def show_histogram_luminance(img):
    hist = cv2.calcHist([img], [0], None, [256], [0, 256])
    plt.figure(figsize=(5, 4))
    plt.bar(np.arange(256), hist[:, 0], color='black', alpha=0.6)
    plt.title("Histogramme de la Luminance (Barres)")
    plt.xlabel('Intensité')
    plt.ylabel('Nombre de pixels')
    plt.xlim([0, 256])
    plt.show()

# Fonction pour appliquer un traitement à l'image bruitée paysage
def paysage_treatment():
    global original_img
    if original_img is not None:
        start_time = time.time()
        blurred_img = cv2.fastNlMeansDenoising(original_img, None, 27, 2, 21)
        end_time = time.time()
        processing_time = end_time - start_time
        show_image(blurred_img, 'processed')
        time_label.config(text=f"Temps d'exécution : {processing_time:.4f} s")

# Fonction pour appliquer le traitement à l'image outils
def tools_treatment():
    global original_img
    if original_img is not None:
        start_time = time.time()

        # Convertir en niveaux de gris
        gray_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)

        # Étape 1: Appliquer une ouverture morphologique (pour retirer le bruit)
        kernel = np.ones((21, 21), np.uint8)
        opened_img = cv2.morphologyEx(gray_img, cv2.MORPH_OPEN, kernel)

        # Étape 2: Soustraire l'image ouverte de l'image originale en niveaux de gris
        subtracted_img = cv2.subtract(gray_img, opened_img)

        # Étape 3: Appliquer un seuillage pour binariser l'image
        _, thresholded_img = cv2.threshold(subtracted_img, 0, 255, cv2.THRESH_OTSU)

        end_time = time.time()
        processing_time = end_time - start_time

        # Afficher l'image seuillée (après soustraction)
        show_image(cv2.cvtColor(thresholded_img, cv2.COLOR_GRAY2BGR), 'processed')
        time_label.config(text=f"Temps d'exécution : {processing_time:.4f} s")

# Méthode (a) : Égalisation des histogrammes des trois canaux RGB séparément
def equalize_rgb_separately():
    global original_img
    if original_img is not None:
        start_time = time.time()
        channels = cv2.split(original_img)
        equalized_channels = [cv2.equalizeHist(ch) for ch in channels]
        equalized_img = cv2.merge(equalized_channels)
        end_time = time.time()
        processing_time = end_time - start_time
        show_image(equalized_img, 'processed')
        time_label.config(text=f"Temps d'exécution : {processing_time:.4f} s")

        # Afficher les histogrammes des canaux RGB égalisés sous forme de barres
        show_histograms_rgb(equalized_img)

# Méthode (b) : Égalisation de la luminance et application à RGB
def equalize_luminance_and_apply_to_rgb():
    global original_img
    if original_img is not None:
        start_time = time.time()
        yuv_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2YUV)
        yuv_img[:, :, 0] = cv2.equalizeHist(yuv_img[:, :, 0])
        equalized_img = cv2.cvtColor(yuv_img, cv2.COLOR_YUV2BGR)
        end_time = time.time()
        processing_time = end_time - start_time
        show_image(equalized_img, 'processed')
        time_label.config(text=f"Temps d'exécution : {processing_time:.4f} s")

        # Afficher l'histogramme de la luminance égalisée sous forme de barres
        show_histogram_luminance(yuv_img[:, :, 0])

# Configuration de l'interface utilisateur avec Tkinter
root = ThemedTk(theme="equilux")
root.configure(bg='#302c2c')
root.geometry("1225x600")
root.title("Application de Traitement d'Images avec OpenCV")

# Panel pour afficher l'image originale
original_panel = ttk.Label(root)  # Utiliser un Label pour afficher l'image originale
original_panel.grid(row=0, column=0, padx=10, pady=10)

# Panel pour afficher l'image traitée
processed_panel = ttk.Label(root)  # Utiliser un Label pour afficher l'image traitée
processed_panel.grid(row=0, column=1, padx=10, pady=10)

# Créer un Frame pour les boutons
button_panel = tk.Frame(root)
button_panel.config(bg='#302c2c')
button_panel.grid(row=0, column=2, padx=5, pady=10, rowspan=6)

# Ajouter des boutons
btn_load = ttk.Button(button_panel, text="Charger Image", command=load_image)
btn_load.grid(row=0, column=0, padx=5, pady=5)

btn_gaussian = ttk.Button(button_panel, text="Réduction de bruit (Paysage)", command=paysage_treatment)
btn_gaussian.grid(row=1, column=0, padx=5, pady=5)

btn_canny = ttk.Button(button_panel, text="Détection de Contours (Outils)", command=tools_treatment)
btn_canny.grid(row=2, column=0, padx=5, pady=5)

btn_equalize_rgb = ttk.Button(button_panel, text="Égalisation RGB Séparée (Lena)", command=equalize_rgb_separately)
btn_equalize_rgb.grid(row=3, column=0, padx=5, pady=5)

btn_equalize_luminance = ttk.Button(button_panel, text="Égalisation Luminance (Lena)", command=equalize_luminance_and_apply_to_rgb)
btn_equalize_luminance.grid(row=4, column=0, padx=5, pady=5)

time_label = ttk.Label(root, text="Temps d'exécution : ")
time_label.grid(row=6, column=0, columnspan=2)

root.mainloop()
