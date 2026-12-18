# Benchmark complet — 52 modèles Edge TPU GitHub — 18 décembre 2026

**Machine** : mini-NucBox-M7-Ultra — Ubuntu 24.04.5 LTS, noyau 7.0.0-44-generic, AMD Ryzen 7 PRO 6850U, 12 Go RAM.
**Clé** : Google Coral USB Accelerator en mode application (`18d1:9302`), liaison libusb via tinygrad, sans pilote gasket/apex.
**Runtime** : CoralTPU-Reborn branche `linux-full-models` (commit `681d91f`), avec `bench/catalog_all.py`.

## Périmètre

- `google-coral/test_data` : 49 modèles `*_edgetpu.tflite` (téléchargés dans `tmp/google_test_data`).
- `google-coral/edgetpu/test_data` : 30 modèles, dont 3 absents du précédent.
- Union : **52 modèles uniques** (liens dans `tmp/all_github_models`).
- **50 modèles exécutés et mesurés** sur les 52 ; 1 non exécutés (voir plus bas) ; 1 modèle (Lite3x) a bloqué la clé pendant le test (voir plus bas).

## Protocole

- `bench/catalog_all.py` : même protocole que `bench/catalog.py` (entrée aléatoire identique et hashée, 10 inférences d'échauffement, 100 inférences chronométrées), **plus les modèles streamés** (chemin séquentiel).
- Deux passes : 250 MHz (`high`) et 500 MHz (`max`).
- Vérification : les hashes de sortie et d'entrée sont identiques entre les deux horloges pour les 50 modèles exécutés.
- Résultat de la vérification : **50/50** modèles avec hashes identiques 250/500 MHz.

## Résultats — 50 modèles exécutés

| Modèle (sans `_edgetpu.tflite`) | Mo | 250 MHz méd. (ms) | min | 500 MHz méd. (ms) | min | ×500/250 | img/s @500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| deeplab_mobilenet_edgetpu_slim_cityscapes_quant | 3.1 | 57.175 | 56.913 | 46.822 | 46.599 | ×1.22 | 21 |
| deeplabv3_mnv2_dm05_pascal_quant | 1.1 | 13.648 | 13.604 | 9.140 | 9.105 | ×1.49 | 109 |
| deeplabv3_mnv2_pascal_quant | 2.9 | 24.941 | 24.913 | 15.049 | 15.021 | ×1.66 | 66 |
| efficientdet_lite0_320_ptq | 6.0 | 33.267 | 33.109 | 25.505 | 25.336 | ×1.30 | 39 |
| efficientdet_lite1_384_ptq | 8.0 | 51.784 | 51.666 | 38.552 | 38.462 | ×1.34 | 26 |
| efficientdet_lite2_448_ptq | 10.7 | 99.607 | 99.220 | 76.184 | 75.856 | ×1.31 | 13 |
| efficientdet_lite3_512_ptq | 15.1 | 122.445 | 122.265 | 88.331 | 88.072 | ×1.39 | 11 |
| efficientnet-edgetpu-L_quant | 13.3 | 37.853 | 37.628 | 28.071 | 27.903 | ×1.35 | 36 |
| efficientnet-edgetpu-L_quant_embedding_extractor | 11.7 | 34.385 | 34.242 | 24.170 | 24.033 | ×1.42 | 41 |
| efficientnet-edgetpu-M_quant | 9.0 | 13.808 | 13.729 | 8.520 | 8.472 | ×1.62 | 117 |
| efficientnet-edgetpu-M_quant_embedding_extractor | 7.6 | 12.083 | 12.041 | 6.567 | 6.512 | ×1.84 | 152 |
| efficientnet-edgetpu-S_quant | 7.0 | 8.793 | 8.741 | 4.799 | 4.772 | ×1.83 | 208 |
| efficientnet-edgetpu-S_quant_embedding_extractor | 5.7 | 8.496 | 8.432 | 4.675 | 4.606 | ×1.82 | 214 |
| inception_v1_224_quant | 7.2 | 4.800 | 4.777 | 2.964 | 2.908 | ×1.62 | 337 |
| inception_v2_224_quant | 12.5 | 15.674 | 15.520 | 15.022 | 14.729 | ×1.04 | 67 |
| inception_v3_299_quant | 25.0 | 54.520 | 53.837 | 52.788 | 52.337 | ×1.03 | 19 |
| inception_v4_299_quant | 44.9 | 104.372 | 103.723 | 101.772 | 101.229 | ×1.03 | 10 |
| keras_lstm_mnist_ptq | 0.1 | — | — | — | — | — | — |
| keras_post_training_unet_mv2_128_quant | 7.2 | 4.234 | 4.205 | 2.663 | 2.612 | ×1.59 | 376 |
| keras_post_training_unet_mv2_256_quant | 7.3 | 35.267 | 35.211 | 27.819 | 27.732 | ×1.27 | 36 |
| mobilenet_edgetpu_0.75_224_post_training_quant | 3.9 | 3.600 | 3.572 | 2.244 | 2.157 | ×1.60 | 446 |
| mobilenet_edgetpu_1.0_224_post_training_quant | 5.1 | 4.291 | 4.221 | 2.552 | 2.528 | ×1.68 | 392 |
| mobilenet_v1_0.25_128_quant | 0.6 | 0.816 | 0.758 | 0.568 | 0.525 | ×1.44 | 1761 |
| mobilenet_v1_0.5_160_quant | 1.5 | 1.405 | 1.355 | 0.946 | 0.885 | ×1.49 | 1057 |
| mobilenet_v1_0.75_192_quant | 2.8 | 2.002 | 1.945 | 1.236 | 1.200 | ×1.62 | 809 |
| mobilenet_v1_1.0_224_l2norm_quant | 5.5 | 3.235 | 3.185 | 1.948 | 1.883 | ×1.66 | 513 |
| mobilenet_v1_1.0_224_ptq_float_io | 4.6 | 3.599 | 3.583 | 2.136 | 2.074 | ×1.68 | 468 |
| mobilenet_v1_1.0_224_ptq_float_io_legacy | 4.8 | 4.048 | 4.003 | 2.509 | 2.462 | ×1.61 | 399 |
| mobilenet_v1_1.0_224_quant | 4.5 | 3.531 | 3.457 | 2.102 | 2.050 | ×1.68 | 476 |
| mobilenet_v1_1.0_224_quant_embedding_extractor | 3.5 | 3.206 | 3.196 | 1.951 | 1.892 | ×1.64 | 513 |
| mobilenet_v2_1.0_224_inat_bird_quant | 4.1 | 3.815 | 3.777 | 2.370 | 2.262 | ×1.61 | 422 |
| mobilenet_v2_1.0_224_inat_insect_quant | 4.1 | 3.814 | 3.780 | 2.316 | 2.238 | ×1.65 | 432 |
| mobilenet_v2_1.0_224_inat_plant_quant | 5.5 | 4.090 | 4.051 | 2.443 | 2.389 | ×1.67 | 409 |
| mobilenet_v2_1.0_224_quant | 4.1 | 3.820 | 3.780 | 2.392 | 2.263 | ×1.60 | 418 |
| movenet_single_pose_lightning_ptq | 3.1 | 6.479 | 6.438 | 4.803 | 4.744 | ×1.35 | 208 |
| movenet_single_pose_thunder_ptq | 7.5 | 14.128 | 14.109 | 9.530 | 9.496 | ×1.48 | 105 |
| ssd_mobilenet_v1_coco_quant_no_nms | 7.4 | 9.610 | 9.547 | 6.249 | 6.133 | ×1.54 | 160 |
| ssd_mobilenet_v1_coco_quant_postprocess | 7.4 | 9.589 | 9.528 | 6.248 | 6.130 | ×1.53 | 160 |
| ssd_mobilenet_v1_fine_tuned_pet | 6.7 | 7.561 | 7.525 | 4.753 | 4.714 | ×1.59 | 210 |
| ssd_mobilenet_v2_coco_quant_no_nms | 6.9 | 10.022 | 9.952 | 6.499 | 6.421 | ×1.54 | 154 |
| ssd_mobilenet_v2_coco_quant_postprocess | 6.9 | 10.021 | 9.960 | 6.502 | 6.422 | ×1.54 | 154 |
| ssd_mobilenet_v2_face_quant_postprocess | 6.7 | 7.715 | 7.670 | 4.641 | 4.589 | ×1.66 | 215 |
| ssdlite_mobiledet_coco_qat_postprocess | 5.4 | 10.846 | 10.778 | 7.086 | 6.969 | ×1.53 | 141 |
| tf2_mobilenet_v1_1.0_224_ptq | 4.8 | 4.052 | 4.002 | 2.508 | 2.462 | ×1.62 | 399 |
| tf2_mobilenet_v2_1.0_224_ptq | 4.4 | 4.386 | 4.323 | 2.759 | 2.697 | ×1.59 | 362 |
| tf2_mobilenet_v3_edgetpu_1.0_224_ptq | 5.3 | 4.448 | 4.432 | 2.764 | 2.738 | ×1.61 | 362 |
| tf2_ssd_mobilenet_v1_fpn_640x640_coco17_ptq | 39.5 | 261.818 | 261.395 | 208.845 | 208.215 | ×1.25 | 5 |
| tf2_ssd_mobilenet_v2_coco17_ptq | 7.1 | 10.441 | 10.387 | 6.752 | 6.661 | ×1.55 | 148 |
| tfhub_tf1_popular_us_products_ptq | 9.7 | 3.952 | 3.898 | 2.400 | 2.387 | ×1.65 | 417 |
| tfhub_tf1_popular_us_products_ptq_fc_split | 9.9 | 9.212 | 9.173 | 7.129 | 7.103 | ×1.29 | 140 |
| tfhub_tf2_resnet_50_imagenet_ptq | 26.3 | 50.759 | 50.402 | 49.483 | 49.258 | ×1.03 | 20 |

## Modèles non exécutés

- `keras_lstm_mnist_ptq_edgetpu.tflite` — programme avec état, sans sortie ni interruption à lire : laissé de côté (il avait collé la clé le 17/12).
- `efficientdet_lite3x_640_ptq_edgetpu.tflite` — **timeout de transfert libusb** en chemin séquentiel (testé avec `CORAL_XFER_TIMEOUT=60000`, il dépasse 60 s sur un transfert et laisse la clé dans un état nécessitant un replug). À retravailler (par ex. découper les transferts d'entrée / vérifier les segments).

## Observations

- Gain médian 500 MHz vs 250 MHz : ×1.57 (de ×1.03 à ×1.84).
- Les modèles streamés (Inception v2/v3/v4, EfficientNet-L, ResNet-50 TF-Hub, etc.) sont limités par l'USB : ×1,03 à ×1,04 seulement entre 250 et 500 MHz.
- Fastest : MobileNet v1 0.25_128 (0,568 ms, ~1 761 img/s) ; MobileNet v1 1.0 l2norm (1,948 ms) ; Inception v1 (2,964 ms).
- Nouveaux modèles compatibles validés par la garde runtime : EfficientDet-Lite0/1/2/3, MoveNet Lightning/Thunder, SSDLite MobileDet, les TF2/TFHub, etc.

## Repro

```bash
cd ~/CoralTPU-Reborn
../coralvenv/bin/python bench/catalog_all.py high tmp/all_no_lite3x  # 250 MHz, 100 iters
../coralvenv/bin/python bench/catalog_all.py max  tmp/all_no_lite3x  # 500 MHz, 100 iters
CORAL_ITERS=1 CORAL_XFER_TIMEOUT=60000 ../coralvenv/bin/python bench/catalog_all.py high tmp/only_lite3x
```

Logs : `results/2026-12-17-linux/catalog_all_high.txt` et `catalog_all_max.txt` (51 lignes chacun).
