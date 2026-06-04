CUDA_VISIBLE_DEVICES=0 \
python3 test_regdb.py \
-b 64 -a agw -d  regdb_rgb \
--iters 100 \
--eps 0.6 --num-instances 16 \
--logs-dir "/opt/data/private/lg/regdb_base/origin/regdb"