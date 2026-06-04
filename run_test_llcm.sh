CUDA_VISIBLE_DEVICES=0 \
python3 test_llcm.py \
-b 64 -a agw -d  regdb_rgb \
--iters 100 \
--eps 0.6 --num-instances 16 \
--logs-dir "/opt/data/private/lg/work1/LLCM_logs/unsupervised/llcm_s2＋ACL+DDA"