CUDA_VISIBLE_DEVICES=0,1 \
python3 train_llcm.py -b 192 -a agw -d  llcm_rgb \
--iters 200 --num-instances 16 \
--data-dir "/opt/data/private/lg/Vi-ReID/data/LLCM" \
--logs-dir "/opt/data/private/lg" \
--trial 0

