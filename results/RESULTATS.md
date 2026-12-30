# Tous les résultats

Fichier créé par `python scripts/verifier.py`. Moyenne ± écart-type sur les graines 17, 42 et 73.

## Scores globaux

| Entraîné sur | Test | Modèle | mIoU | mDice |
|---|---|---|---|---|
| Sugar Beets | Sugar Beets | YOLO11n-seg | 0,725 ± 0,012 | 0,798 ± 0,014 |
| Sugar Beets | Sugar Beets | U-Net++ | 0,719 ± 0,007 | 0,798 ± 0,007 |
| Sugar Beets | Sugar Beets | U-Net | 0,708 ± 0,005 | 0,785 ± 0,006 |
| Sugar Beets | Sugar Beets | DeepLabV3+ | 0,686 ± 0,027 | 0,759 ± 0,034 |
| Sugar Beets | Sugar Beets | RGB + NIR | 0,751 ± 0,062 | 0,822 ± 0,067 |
| Sugar Beets | Sugar Beets | RGB | 0,719 ± 0,032 | 0,794 ± 0,035 |
| Sugar Beets | Sugar Beets | RGB + perte pondérée | 0,669 ± 0,004 | 0,744 ± 0,003 |
| Sugar Beets | Sugar Beets | RGB + NIR + perte pondérée | 0,664 ± 0,095 | 0,737 ± 0,108 |
| Sugar Beets | CWFID | YOLO11n-seg | 0,515 ± 0,015 | 0,606 ± 0,024 |
| Sugar Beets | CWFID | U-Net++ | 0,477 ± 0,022 | 0,559 ± 0,038 |
| Sugar Beets | CWFID | DeepLabV3+ | 0,473 ± 0,009 | 0,552 ± 0,021 |
| Sugar Beets | CWFID | U-Net | 0,469 ± 0,003 | 0,548 ± 0,005 |
| WeedMap | WeedMap | U-Net++ | 0,772 ± 0,007 | 0,861 ± 0,004 |
| WeedMap | WeedMap | SegFormer-B0 | 0,744 ± 0,008 | 0,842 ± 0,007 |
| WeedMap | WeedMap | DeepLabV3+ | 0,691 ± 0,004 | 0,803 ± 0,003 |
| WeedMap | CWFID | DeepLabV3+ | 0,546 ± 0,001 | 0,594 ± 0,001 |
| WeedMap | CWFID | SegFormer-B0 | 0,542 ± 0,007 | 0,591 ± 0,005 |
| WeedMap | CWFID | U-Net++ | 0,536 ± 0,007 | 0,587 ± 0,005 |

## Classe sol

| Entraîné sur | Test | Modèle | IoU | Dice (= F1) | Précision | Rappel |
|---|---|---|---|---|---|---|
| Sugar Beets | Sugar Beets | YOLO11n-seg | 0,998 ± 0,000 | 0,999 ± 0,000 | 1,000 ± 0,000 | 0,999 ± 0,000 |
| Sugar Beets | Sugar Beets | U-Net++ | 0,998 ± 0,000 | 0,999 ± 0,000 | 0,999 ± 0,000 | 0,999 ± 0,000 |
| Sugar Beets | Sugar Beets | U-Net | 0,998 ± 0,000 | 0,999 ± 0,000 | 0,999 ± 0,000 | 0,999 ± 0,000 |
| Sugar Beets | Sugar Beets | DeepLabV3+ | 0,998 ± 0,001 | 0,999 ± 0,000 | 0,999 ± 0,000 | 0,998 ± 0,001 |
| Sugar Beets | Sugar Beets | RGB + NIR | 0,999 ± 0,000 | 1,000 ± 0,000 | 1,000 ± 0,000 | 1,000 ± 0,000 |
| Sugar Beets | Sugar Beets | RGB | 0,999 ± 0,000 | 1,000 ± 0,000 | 1,000 ± 0,000 | 0,999 ± 0,000 |
| Sugar Beets | Sugar Beets | RGB + perte pondérée | 0,997 ± 0,000 | 0,999 ± 0,000 | 1,000 ± 0,000 | 0,997 ± 0,000 |
| Sugar Beets | Sugar Beets | RGB + NIR + perte pondérée | 0,993 ± 0,009 | 0,996 ± 0,004 | 1,000 ± 0,000 | 0,993 ± 0,009 |
| Sugar Beets | CWFID | YOLO11n-seg | 0,978 ± 0,001 | 0,989 ± 0,000 | 0,992 ± 0,001 | 0,986 ± 0,001 |
| Sugar Beets | CWFID | U-Net++ | 0,985 ± 0,000 | 0,993 ± 0,000 | 0,995 ± 0,001 | 0,990 ± 0,001 |
| Sugar Beets | CWFID | DeepLabV3+ | 0,982 ± 0,001 | 0,991 ± 0,000 | 0,996 ± 0,001 | 0,986 ± 0,001 |
| Sugar Beets | CWFID | U-Net | 0,985 ± 0,001 | 0,993 ± 0,001 | 0,994 ± 0,002 | 0,991 ± 0,001 |
| WeedMap | WeedMap | U-Net++ | 0,973 ± 0,002 | 0,987 ± 0,001 | 0,987 ± 0,001 | 0,986 ± 0,003 |
| WeedMap | WeedMap | SegFormer-B0 | 0,969 ± 0,000 | 0,984 ± 0,000 | 0,985 ± 0,002 | 0,984 ± 0,002 |
| WeedMap | WeedMap | DeepLabV3+ | 0,955 ± 0,002 | 0,977 ± 0,001 | 0,984 ± 0,001 | 0,971 ± 0,003 |
| WeedMap | CWFID | DeepLabV3+ | 0,986 ± 0,000 | 0,993 ± 0,000 | 0,994 ± 0,002 | 0,992 ± 0,001 |
| WeedMap | CWFID | SegFormer-B0 | 0,985 ± 0,003 | 0,992 ± 0,001 | 0,998 ± 0,001 | 0,987 ± 0,003 |
| WeedMap | CWFID | U-Net++ | 0,982 ± 0,003 | 0,991 ± 0,002 | 0,989 ± 0,007 | 0,993 ± 0,004 |

## Classe culture

| Entraîné sur | Test | Modèle | IoU | Dice (= F1) | Précision | Rappel |
|---|---|---|---|---|---|---|
| Sugar Beets | Sugar Beets | YOLO11n-seg | 0,872 ± 0,006 | 0,932 ± 0,003 | 0,909 ± 0,004 | 0,955 ± 0,003 |
| Sugar Beets | Sugar Beets | U-Net++ | 0,841 ± 0,006 | 0,914 ± 0,003 | 0,897 ± 0,010 | 0,931 ± 0,004 |
| Sugar Beets | Sugar Beets | U-Net | 0,840 ± 0,003 | 0,913 ± 0,002 | 0,909 ± 0,008 | 0,917 ± 0,007 |
| Sugar Beets | Sugar Beets | DeepLabV3+ | 0,831 ± 0,005 | 0,908 ± 0,003 | 0,901 ± 0,003 | 0,915 ± 0,007 |
| Sugar Beets | Sugar Beets | RGB + NIR | 0,877 ± 0,018 | 0,934 ± 0,010 | 0,917 ± 0,024 | 0,952 ± 0,006 |
| Sugar Beets | Sugar Beets | RGB | 0,853 ± 0,014 | 0,921 ± 0,008 | 0,894 ± 0,017 | 0,950 ± 0,011 |
| Sugar Beets | Sugar Beets | RGB + perte pondérée | 0,801 ± 0,027 | 0,889 ± 0,017 | 0,831 ± 0,025 | 0,956 ± 0,006 |
| Sugar Beets | Sugar Beets | RGB + NIR + perte pondérée | 0,775 ± 0,109 | 0,870 ± 0,072 | 0,801 ± 0,117 | 0,961 ± 0,004 |
| Sugar Beets | CWFID | YOLO11n-seg | 0,117 ± 0,045 | 0,207 ± 0,072 | 0,181 ± 0,057 | 0,243 ± 0,096 |
| Sugar Beets | CWFID | U-Net++ | 0,094 ± 0,088 | 0,164 ± 0,141 | 0,118 ± 0,090 | 0,278 ± 0,292 |
| Sugar Beets | CWFID | DeepLabV3+ | 0,070 ± 0,050 | 0,129 ± 0,087 | 0,098 ± 0,061 | 0,191 ± 0,149 |
| Sugar Beets | CWFID | U-Net | 0,074 ± 0,031 | 0,138 ± 0,052 | 0,104 ± 0,035 | 0,204 ± 0,096 |
| WeedMap | WeedMap | U-Net++ | 0,774 ± 0,019 | 0,873 ± 0,012 | 0,827 ± 0,038 | 0,925 ± 0,021 |
| WeedMap | WeedMap | SegFormer-B0 | 0,726 ± 0,003 | 0,841 ± 0,002 | 0,794 ± 0,007 | 0,894 ± 0,011 |
| WeedMap | WeedMap | DeepLabV3+ | 0,615 ± 0,009 | 0,762 ± 0,007 | 0,675 ± 0,011 | 0,874 ± 0,001 |
| WeedMap | CWFID | DeepLabV3+ | 0,000 ± 0,000 | 0,000 ± 0,001 | 0,028 ± 0,049 | 0,000 ± 0,000 |
| WeedMap | CWFID | SegFormer-B0 | 0,000 ± 0,000 | 0,000 ± 0,000 | 0,020 ± 0,013 | 0,000 ± 0,000 |
| WeedMap | CWFID | U-Net++ | 0,001 ± 0,001 | 0,002 ± 0,003 | 0,023 ± 0,024 | 0,001 ± 0,001 |

## Classe adventice

| Entraîné sur | Test | Modèle | IoU | Dice (= F1) | Précision | Rappel |
|---|---|---|---|---|---|---|
| Sugar Beets | Sugar Beets | YOLO11n-seg | 0,303 ± 0,037 | 0,465 ± 0,042 | 0,405 ± 0,092 | 0,564 ± 0,042 |
| Sugar Beets | Sugar Beets | U-Net++ | 0,318 ± 0,014 | 0,483 ± 0,017 | 0,448 ± 0,063 | 0,533 ± 0,051 |
| Sugar Beets | Sugar Beets | U-Net | 0,285 ± 0,013 | 0,444 ± 0,016 | 0,361 ± 0,027 | 0,578 ± 0,034 |
| Sugar Beets | Sugar Beets | DeepLabV3+ | 0,230 ± 0,077 | 0,370 ± 0,099 | 0,287 ± 0,134 | 0,597 ± 0,068 |
| Sugar Beets | Sugar Beets | RGB + NIR | 0,378 ± 0,168 | 0,533 ± 0,192 | 0,690 ± 0,014 | 0,469 ± 0,233 |
| Sugar Beets | Sugar Beets | RGB | 0,304 ± 0,083 | 0,463 ± 0,098 | 0,637 ± 0,025 | 0,371 ± 0,118 |
| Sugar Beets | Sugar Beets | RGB + perte pondérée | 0,208 ± 0,017 | 0,345 ± 0,024 | 0,226 ± 0,028 | 0,740 ± 0,070 |
| Sugar Beets | Sugar Beets | RGB + NIR + perte pondérée | 0,224 ± 0,169 | 0,343 ± 0,248 | 0,243 ± 0,186 | 0,733 ± 0,116 |
| Sugar Beets | CWFID | YOLO11n-seg | 0,451 ± 0,003 | 0,621 ± 0,002 | 0,622 ± 0,021 | 0,622 ± 0,022 |
| Sugar Beets | CWFID | U-Net++ | 0,353 ± 0,048 | 0,521 ± 0,051 | 0,610 ± 0,065 | 0,466 ± 0,100 |
| Sugar Beets | CWFID | DeepLabV3+ | 0,366 ± 0,023 | 0,535 ± 0,025 | 0,560 ± 0,021 | 0,517 ± 0,064 |
| Sugar Beets | CWFID | U-Net | 0,346 ± 0,035 | 0,513 ± 0,039 | 0,590 ± 0,012 | 0,456 ± 0,058 |
| WeedMap | WeedMap | U-Net++ | 0,568 ± 0,001 | 0,725 ± 0,001 | 0,814 ± 0,008 | 0,654 ± 0,004 |
| WeedMap | WeedMap | SegFormer-B0 | 0,538 ± 0,021 | 0,700 ± 0,018 | 0,798 ± 0,033 | 0,625 ± 0,048 |
| WeedMap | WeedMap | DeepLabV3+ | 0,504 ± 0,007 | 0,670 ± 0,006 | 0,715 ± 0,037 | 0,632 ± 0,032 |
| WeedMap | CWFID | DeepLabV3+ | 0,651 ± 0,003 | 0,788 ± 0,002 | 0,689 ± 0,008 | 0,921 ± 0,020 |
| WeedMap | CWFID | SegFormer-B0 | 0,640 ± 0,017 | 0,781 ± 0,013 | 0,654 ± 0,021 | 0,969 ± 0,008 |
| WeedMap | CWFID | U-Net++ | 0,625 ± 0,017 | 0,769 ± 0,013 | 0,703 ± 0,037 | 0,857 ± 0,088 |

## Matrices de confusion

Part des pixels de chaque classe réelle, en %, somme des 3 graines. « adventice → sol » = adventice prédite comme sol.

| Entraîné sur | Test | Modèle | sol → sol | sol → culture | sol → adventice | culture → sol | culture → culture | culture → adventice | adventice → sol | adventice → culture | adventice → adventice |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Sugar Beets | Sugar Beets | YOLO11n-seg | 99,9 | 0,0 | 0,1 | 3,6 | 95,5 | 0,9 | 30,5 | 13,2 | 56,4 |
| Sugar Beets | Sugar Beets | U-Net++ | 99,9 | 0,1 | 0,0 | 5,9 | 93,1 | 1,0 | 30,1 | 16,6 | 53,3 |
| Sugar Beets | Sugar Beets | U-Net | 99,9 | 0,0 | 0,1 | 6,2 | 91,7 | 2,1 | 29,0 | 13,2 | 57,8 |
| Sugar Beets | Sugar Beets | DeepLabV3+ | 99,8 | 0,0 | 0,1 | 6,6 | 91,5 | 1,9 | 26,9 | 13,3 | 59,7 |
| Sugar Beets | Sugar Beets | RGB + NIR | 100,0 | 0,0 | 0,0 | 3,8 | 95,2 | 1,0 | 29,7 | 23,4 | 46,9 |
| Sugar Beets | Sugar Beets | RGB | 99,9 | 0,0 | 0,0 | 3,8 | 95,0 | 1,2 | 31,3 | 31,6 | 37,1 |
| Sugar Beets | Sugar Beets | RGB + perte pondérée | 99,7 | 0,1 | 0,2 | 0,9 | 95,6 | 3,5 | 11,4 | 14,6 | 74,0 |
| Sugar Beets | Sugar Beets | RGB + NIR + perte pondérée | 99,3 | 0,1 | 0,5 | 0,9 | 96,1 | 3,0 | 9,6 | 17,1 | 73,3 |
| Sugar Beets | CWFID | YOLO11n-seg | 98,6 | 0,3 | 1,2 | 14,2 | 24,3 | 61,5 | 9,4 | 28,4 | 62,2 |
| Sugar Beets | CWFID | U-Net++ | 99,0 | 0,3 | 0,7 | 7,1 | 27,8 | 65,1 | 6,0 | 47,4 | 46,6 |
| Sugar Beets | CWFID | DeepLabV3+ | 98,6 | 0,3 | 1,1 | 6,5 | 19,1 | 74,4 | 4,9 | 43,4 | 51,7 |
| Sugar Beets | CWFID | U-Net | 99,1 | 0,3 | 0,6 | 8,2 | 20,4 | 71,4 | 7,5 | 46,8 | 45,6 |
| WeedMap | WeedMap | U-Net++ | 98,6 | 1,0 | 0,4 | 6,7 | 92,5 | 0,8 | 32,1 | 2,6 | 65,4 |
| WeedMap | WeedMap | SegFormer-B0 | 98,4 | 1,2 | 0,4 | 9,8 | 89,4 | 0,8 | 34,8 | 2,7 | 62,5 |
| WeedMap | WeedMap | DeepLabV3+ | 97,1 | 2,2 | 0,7 | 12,3 | 87,4 | 0,3 | 32,7 | 4,1 | 63,2 |
| WeedMap | CWFID | DeepLabV3+ | 99,2 | 0,0 | 0,8 | 6,0 | 0,0 | 94,0 | 7,8 | 0,1 | 92,1 |
| WeedMap | CWFID | SegFormer-B0 | 98,7 | 0,0 | 1,3 | 2,6 | 0,0 | 97,4 | 3,0 | 0,1 | 96,9 |
| WeedMap | CWFID | U-Net++ | 99,3 | 0,0 | 0,7 | 15,2 | 0,1 | 84,7 | 13,7 | 0,5 | 85,7 |

## Entraînements

Pertes et mIoU à l'époque retenue (meilleure sur la validation). Le détail par époque est dans chaque `history.csv`.

| Dataset | Modèle | Graine | Époques | Époque retenue | Perte train | Perte validation | mIoU train | mIoU validation |
|---|---|---|---|---|---|---|---|---|
| Sugar Beets | DeepLabV3+ | 17 | 25 | 25 | 0,230 | 0,357 | 0,774 | 0,736 |
| Sugar Beets | DeepLabV3+ | 42 | 25 | 19 | 0,240 | 0,380 | 0,751 | 0,724 |
| Sugar Beets | DeepLabV3+ | 73 | 25 | 25 | 0,233 | 0,345 | 0,755 | 0,726 |
| Sugar Beets | RGB | 17 | 25 | 20 | 0,019 | 0,008 | 0,707 | 0,706 |
| Sugar Beets | RGB | 42 | 25 | 19 | 0,017 | 0,007 | 0,733 | 0,746 |
| Sugar Beets | RGB | 73 | 25 | 20 | 0,016 | 0,007 | 0,760 | 0,775 |
| Sugar Beets | RGB + perte pondérée | 17 | 25 | 24 | 0,521 | 0,602 | 0,668 | 0,721 |
| Sugar Beets | RGB + perte pondérée | 42 | 15 | 7 | 0,751 | 0,803 | 0,559 | 0,711 |
| Sugar Beets | RGB + perte pondérée | 73 | 25 | 24 | 0,524 | 0,662 | 0,688 | 0,712 |
| Sugar Beets | RGB + NIR | 17 | 25 | 25 | 0,013 | 0,007 | 0,802 | 0,742 |
| Sugar Beets | RGB + NIR | 42 | 25 | 22 | 0,012 | 0,007 | 0,819 | 0,788 |
| Sugar Beets | RGB + NIR | 73 | 25 | 23 | 0,012 | 0,006 | 0,824 | 0,806 |
| Sugar Beets | RGB + NIR + perte pondérée | 17 | 25 | 21 | 0,389 | 0,548 | 0,759 | 0,785 |
| Sugar Beets | RGB + NIR + perte pondérée | 42 | 12 | 4 | 0,819 | 0,898 | 0,550 | 0,629 |
| Sugar Beets | RGB + NIR + perte pondérée | 73 | 25 | 18 | 0,441 | 0,649 | 0,731 | 0,779 |
| Sugar Beets | U-Net | 17 | 25 | 24 | 0,230 | 0,384 | 0,760 | 0,735 |
| Sugar Beets | U-Net | 42 | 25 | 25 | 0,212 | 0,364 | 0,776 | 0,753 |
| Sugar Beets | U-Net | 73 | 25 | 19 | 0,252 | 0,367 | 0,746 | 0,728 |
| Sugar Beets | U-Net++ | 17 | 25 | 25 | 0,212 | 0,366 | 0,790 | 0,752 |
| Sugar Beets | U-Net++ | 42 | 25 | 19 | 0,224 | 0,362 | 0,758 | 0,743 |
| Sugar Beets | U-Net++ | 73 | 25 | 24 | 0,209 | 0,358 | 0,795 | 0,715 |
| Sugar Beets | YOLO11n-seg | 17 | 25 | 22 |  |  |  | mAP50-95 masques 0,297 |
| Sugar Beets | YOLO11n-seg | 42 | 25 | 24 |  |  |  | mAP50-95 masques 0,296 |
| Sugar Beets | YOLO11n-seg | 73 | 25 | 23 |  |  |  | mAP50-95 masques 0,296 |
| WeedMap | DeepLabV3+ | 17 | 13 | 5 | 0,463 | 0,608 | 0,651 | 0,688 |
| WeedMap | DeepLabV3+ | 42 | 18 | 10 | 0,385 | 0,577 | 0,678 | 0,698 |
| WeedMap | DeepLabV3+ | 73 | 15 | 7 | 0,427 | 0,598 | 0,662 | 0,691 |
| WeedMap | SegFormer-B0 | 17 | 23 | 15 | 0,284 | 0,522 | 0,749 | 0,731 |
| WeedMap | SegFormer-B0 | 42 | 25 | 23 | 0,269 | 0,511 | 0,761 | 0,740 |
| WeedMap | SegFormer-B0 | 73 | 21 | 13 | 0,294 | 0,512 | 0,744 | 0,743 |
| WeedMap | U-Net++ | 17 | 21 | 13 | 0,272 | 0,534 | 0,759 | 0,732 |
| WeedMap | U-Net++ | 42 | 20 | 12 | 0,325 | 0,527 | 0,744 | 0,743 |
| WeedMap | U-Net++ | 73 | 20 | 12 | 0,291 | 0,535 | 0,749 | 0,725 |
