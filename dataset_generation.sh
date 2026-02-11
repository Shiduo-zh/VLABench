N_SAMPLE=60
OFFSET=0
rm -rf /raid/jade/.cache/lerobot-data/vlabench/select_toy
task_names=("select_toy") # add more task here
save_dir="/raid/jade/.cache/lerobot-data"

for task_name in "${task_names[@]}"; do # add more process here
    commands=(
        "python scripts/trajectory_generate_lerobot.py --task-name $task_name --repo-id jadechoghari/$task_name --n-sample $N_SAMPLE --start-id $((0 * N_SAMPLE + OFFSET)) --save-dir $save_dir --push-to-hub"
    )

    echo "Running tasks for: $task_name"

    for cmd in "${commands[@]}"; do
        echo "Starting: $cmd"
        $cmd &
    done

    wait  # 等待当前任务名称的所有命令执行完成
    echo "Completed tasks for: $task_name"
done

echo "All processes for all tasks have completed."