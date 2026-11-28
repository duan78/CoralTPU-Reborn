| Model | On the host | Google 250 MHz | New runtime 250 MHz | New runtime 500 MHz | Ratio at 500 MHz | Same output |
|---|---|---:|---:|---:|---:|---|
| deeplabv3_mnv2_pascal_quant_edgetpu.tflite | RESIZE_BILINEAR, QUANTIZE, CONCATENATION, CONV_2D, ARG_MAX | 795.68 ms (650.13) | 30.80 ms (30.04) * | 19.89 ms (19.45) * | 40.00 | - |
| efficientdet_lite0_320_ptq_edgetpu.tflite | RESHAPE, CONCATENATION, LOGISTIC, DEQUANTIZE, detection postprocess | 103.21 ms (100.38) | 67.23 ms (60.42) * | 59.83 ms (53.28) * | 1.73 | - |
| movenet_single_pose_thunder_ptq_edgetpu.tflite | CAST, QUANTIZE, ARG_MAX, FLOOR_DIV, RESHAPE, MUL, SUB, PACK, DEQUANTIZE, GATHER_ND, UNPACK, ADD, SQRT, DIV, CONCATENATION | 36.73 ms (34.26) | 20.21 ms (18.07) * | 16.54 ms (13.60) * | 2.22 | - |
| ssdlite_mobiledet_edgetpu_320x320_coco_full_integer_quant_edgetpu.tflite | DEQUANTIZE, detection postprocess | 19.22 ms (18.77) | 15.01 ms (13.53) * | 10.97 ms (9.71) * | 1.75 | - |
| movenet_single_pose_lightning_ptq_edgetpu.tflite | CAST, QUANTIZE, ARG_MAX, FLOOR_DIV, RESHAPE, MUL, SUB, PACK, DEQUANTIZE, GATHER_ND, UNPACK, ADD, SQRT, DIV, CONCATENATION | 19.09 ms (17.99) | 9.72 ms (8.31) * | 8.58 ms (7.20) * | 2.22 | - |
| ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite | DEQUANTIZE, detection postprocess | 16.84 ms (16.58) | 13.79 ms (12.63) * | 10.20 ms (8.99) * | 1.65 | - |
| efficientnet-edgetpu-M_quant_edgetpu.tflite | nothing | 12.56 ms (12.49) | 12.97 ms (12.84) | 7.74 ms (7.58) | 1.62 | yes |
| mobilenet_v1_1.0_224_l2norm_quant_edgetpu.tflite | L2_NORMALIZATION, QUANTIZE, CONV_2D, MUL, RESHAPE, SOFTMAX | 10.09 ms (9.56) | 3.52 ms (3.45) * | 2.14 ms (2.09) * | 4.72 | - |
| efficientnet-edgetpu-S_quant_edgetpu.tflite | nothing | 8.65 ms (8.57) | 8.63 ms (8.52) | 4.83 ms (4.75) | 1.79 | yes |
| ssd_mobilenet_v2_face_quant_postprocess_edgetpu.tflite | DEQUANTIZE, detection postprocess | 8.55 ms (8.41) | 8.36 ms (8.13) * | 5.03 ms (4.81) * | 1.70 | - |
| mobilenet_v2_1.0_224_inat_bird_quant_edgetpu.tflite | nothing | 4.40 ms (4.27) | 4.31 ms (4.23) | 2.75 ms (2.68) | 1.60 | yes |
| mobilenet_v2_1.0_224_quant_edgetpu.tflite | nothing | 4.36 ms (4.27) | 4.35 ms (4.25) | 2.76 ms (2.69) | 1.58 | yes |
| mobilenet_v2_1.0_224_inat_insect_quant_edgetpu.tflite | nothing | 4.16 ms (4.01) | 4.02 ms (3.95) | 2.53 ms (2.45) | 1.65 | yes |
| custom_compiled_edgetpu.tflite | nothing | 4.10 ms (4.01) | 4.04 ms (3.95) | 2.48 ms (2.42) | 1.65 | yes |
| mobilenet_v2_1.0_224_inat_plant_quant_edgetpu.tflite | nothing | 4.06 ms (3.98) | 4.02 ms (3.94) | 2.52 ms (2.44) | 1.61 | yes |
| mobilenet_v1_1.0_224_quant_embedding_extractor_edgetpu.tflite | nothing | 3.63 ms (3.47) | 3.49 ms (3.41) | 2.14 ms (2.08) | 1.70 | yes |

Median (minimum) in ms. * the new runtime's time is the Edge TPU program alone: the host operations are left to the caller.
