srun --partition=general \
        --time=12:00:00 \
        --nodes=1 \
        --ntasks=1 \
        --cpus-per-task=64 \
        --mem=256g \
        --pty /bin/bash