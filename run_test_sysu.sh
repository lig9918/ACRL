CUDA_VISIBLE_DEVICES=0 \
python3 test_sysu.py \
-b 64 -a agw -d  sysu_all \
--iters 200 \
--eps 0.6 \
--num-instances 16 \
--logs-dir "/opt/data/private/lg/GPU_2_4/origin"
