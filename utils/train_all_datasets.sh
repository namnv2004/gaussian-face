#!/usr/bin/env bash
#################################################
# Batch Training Script
# Train tất cả datasets trong FaceVerse3D với env_light_00001
# Supports 3 modes: full, binary-only, mediapipe-only
# Skip datasets bị lỗi và tiếp tục chạy
#################################################

# Không dùng set -e để có thể skip lỗi và tiếp tục

# Parse arguments
MODE="${1:-full}"  # Default: full

if [[ ! "$MODE" =~ ^(full|binary-only|mediapipe-only)$ ]]; then
    echo "Usage: $0 [full|binary-only|mediapipe-only]"
    echo ""
    echo "Modes:"
    echo "  full           - Train cả binary và mediapipe (default)"
    echo "  binary-only    - Chỉ train sfm_binary"
    echo "  mediapipe-only - Chỉ train sfm_mediapipe"
    echo ""
    echo "Example: $0 mediapipe-only"
    exit 1
fi

PROJECT_ROOT="/home/nam/Project/gaussian-face"
FACEVERSE_DIR="${PROJECT_ROOT}/FaceVerse3D"
ENV_NAME="env_light_00001"
NUM_CAMS=10

# Tự động phát hiện tất cả datasets
if [ ! -d "$FACEVERSE_DIR" ]; then
    echo "ERROR: FaceVerse3D directory not found: $FACEVERSE_DIR"
    exit 1
fi

# Lấy danh sách tất cả datasets
DATASETS=($(ls -d "${FACEVERSE_DIR}"/[0-9]*/ 2>/dev/null | xargs -n1 basename | sort))

if [ ${#DATASETS[@]} -eq 0 ]; then
    echo "ERROR: No datasets found in $FACEVERSE_DIR"
    exit 1
fi

echo "==========================================="
echo " Batch Training - Mode: ${MODE}"
echo "==========================================="
echo "Environment:  ${ENV_NAME}"
echo "Cameras:      ${NUM_CAMS}"
echo "Mode:         ${MODE}"
echo "Total datasets: ${#DATASETS[@]}"
echo "Start time:   $(date '+%Y-%m-%d %H:%M:%S')"
echo "==========================================="
echo ""

# Activate virtual environment
source "${PROJECT_ROOT}/.venv/bin/activate"

# Statistics
TOTAL=${#DATASETS[@]}
SUCCESS=0
FAILED=0
SKIPPED=0
SUCCESS_LIST=()
FAILED_LIST=()
SKIPPED_LIST=()
START_TIME=$(date +%s)

# Chạy tuần tự từng dataset
for idx in "${!DATASETS[@]}"; do
    dataset="${DATASETS[$idx]}"
    current=$((idx + 1))
    
    echo ""
    echo "==========================================="
    echo " [${current}/${TOTAL}] Processing: ${dataset}"
    echo "==========================================="
    echo ""
    
    # Kiểm tra dataset có env_light_00001 không
    FIRST_CAM="${FACEVERSE_DIR}/${dataset}/cam_00001"
    if [ ! -f "${FIRST_CAM}/${ENV_NAME}.exr" ]; then
        echo "⚠ SKIP: ${ENV_NAME}.exr not found in ${FIRST_CAM}/"
        SKIPPED_LIST+=("${dataset}")
        ((SKIPPED++))
        echo ""
        continue
    fi
    
    # Kiểm tra xem đã train xong chưa (có checkpoint 15000)
    # Logic kiểm tra checkpoint tùy theo mode
    SHOULD_SKIP=false
    
    if [ "$MODE" == "full" ]; then
        # Full mode: kiểm tra cả binary và mediapipe
        OUTPUT_DIR_BINARY="${PROJECT_ROOT}/output/${dataset}/${ENV_NAME}/sfm_binary"
        OUTPUT_DIR_MEDIAPIPE="${PROJECT_ROOT}/output/${dataset}/${ENV_NAME}/sfm_mediapipe"
        
        # Check if both are trained
        if [ -d "${OUTPUT_DIR_BINARY}/point_cloud/iteration_15000" ] && \
           [ -d "${OUTPUT_DIR_MEDIAPIPE}/point_cloud/iteration_15000" ]; then
            echo "⚠ SKIP: Already trained (both models have checkpoint 15000)"
            SHOULD_SKIP=true
        fi
    elif [ "$MODE" == "binary-only" ]; then
        OUTPUT_DIR="${PROJECT_ROOT}/output/${dataset}/${ENV_NAME}/sfm_binary"
        if [ -d "${OUTPUT_DIR}/point_cloud/iteration_15000" ]; then
            echo "⚠ SKIP: Already trained (checkpoint 15000 exists)"
            SHOULD_SKIP=true
        fi
    elif [ "$MODE" == "mediapipe-only" ]; then
        OUTPUT_DIR="${PROJECT_ROOT}/output/${dataset}/${ENV_NAME}/sfm_mediapipe"
        if [ -d "${OUTPUT_DIR}/point_cloud/iteration_15000" ]; then
            echo "⚠ SKIP: Already trained (checkpoint 15000 exists)"
            SHOULD_SKIP=true
        fi
    fi
    
    if [ "$SHOULD_SKIP" == true ]; then
        SKIPPED_LIST+=("${dataset}")
        ((SKIPPED++))
        echo ""
        continue
    fi
    
    # Xóa thư mục output trước khi train mới (theo mode)
    if [ "$MODE" == "full" ]; then
        if [ -d "${OUTPUT_DIR_BINARY}" ]; then
            echo "Cleaning up previous sfm_binary output directory..."
            rm -rf "${OUTPUT_DIR_BINARY}"
        fi
        if [ -d "${OUTPUT_DIR_MEDIAPIPE}" ]; then
            echo "Cleaning up previous sfm_mediapipe output directory..."
            rm -rf "${OUTPUT_DIR_MEDIAPIPE}"
        fi
    else
        if [ -d "${OUTPUT_DIR}" ]; then
            echo "Cleaning up previous output directory..."
            rm -rf "${OUTPUT_DIR}"
        fi
    fi
    
    # Chạy pipeline với flag tương ứng
    # Catch lỗi và tiếp tục với dataset tiếp theo
    TRAIN_FLAG=""
    if [ "$MODE" == "binary-only" ]; then
        TRAIN_FLAG="--binary-only"
    elif [ "$MODE" == "mediapipe-only" ]; then
        TRAIN_FLAG="--mediapipe-only"
    fi
    
    if [ -n "$TRAIN_FLAG" ]; then
        if "${PROJECT_ROOT}/utils/train_sfm_pipeline.sh" "${dataset}" "${ENV_NAME}" "${NUM_CAMS}" "${TRAIN_FLAG}" 2>&1; then
            EXIT_CODE=0
        else
            EXIT_CODE=$?
        fi
    else
        # Full mode: không có flag
        if "${PROJECT_ROOT}/utils/train_sfm_pipeline.sh" "${dataset}" "${ENV_NAME}" "${NUM_CAMS}" 2>&1; then
            EXIT_CODE=0
        else
            EXIT_CODE=$?
        fi
    fi
    
    # Kiểm tra kết quả: có checkpoint 15000 không?
    SUCCESS_CHECK=false
    
    if [ "$MODE" == "full" ]; then
        # Full mode: kiểm tra cả hai
        if [ $EXIT_CODE -eq 0 ] && \
           [ -d "${OUTPUT_DIR_BINARY}/point_cloud/iteration_15000" ] && \
           [ -d "${OUTPUT_DIR_MEDIAPIPE}/point_cloud/iteration_15000" ]; then
            SUCCESS_CHECK=true
        fi
    elif [ "$MODE" == "binary-only" ]; then
        if [ $EXIT_CODE -eq 0 ] && [ -d "${OUTPUT_DIR}/point_cloud/iteration_15000" ]; then
            SUCCESS_CHECK=true
        fi
    elif [ "$MODE" == "mediapipe-only" ]; then
        if [ $EXIT_CODE -eq 0 ] && [ -d "${OUTPUT_DIR}/point_cloud/iteration_15000" ]; then
            SUCCESS_CHECK=true
        fi
    fi
    
    if [ "$SUCCESS_CHECK" == true ]; then
        echo ""
        echo "✓ SUCCESS: Dataset ${dataset} completed"
        SUCCESS_LIST+=("${dataset}")
        ((SUCCESS++))
    else
        echo ""
        echo "✗ FAILED: Dataset ${dataset} (exit code: ${EXIT_CODE})"
        FAILED_LIST+=("${dataset}")
        ((FAILED++))
        
        # Clean up failed output để tránh conflict lần sau
        if [ "$MODE" == "full" ]; then
            if [ -d "${OUTPUT_DIR_BINARY}" ]; then
                echo "  Cleaning up failed sfm_binary output..."
                rm -rf "${OUTPUT_DIR_BINARY}"
            fi
            if [ -d "${OUTPUT_DIR_MEDIAPIPE}" ]; then
                echo "  Cleaning up failed sfm_mediapipe output..."
                rm -rf "${OUTPUT_DIR_MEDIAPIPE}"
            fi
        else
            if [ -d "${OUTPUT_DIR}" ]; then
                echo "  Cleaning up failed output..."
                rm -rf "${OUTPUT_DIR}"
            fi
        fi
    fi
    
    # Progress update
    echo ""
    echo "Progress: ${current}/${TOTAL} | Success: ${SUCCESS} | Failed: ${FAILED} | Skipped: ${SKIPPED}"
    
    if [ $current -lt $TOTAL ]; then
        echo "Waiting 5 seconds before next dataset..."
        sleep 5
    fi
done

####################
# FINAL SUMMARY     #
####################

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))
HOURS=$((DURATION / 3600))
MINUTES=$(((DURATION % 3600) / 60))
SECONDS=$((DURATION % 60))

echo ""
echo "==========================================="
echo " ✓ BATCH TRAINING COMPLETED"
echo "==========================================="
echo "Mode:         ${MODE}"
echo "End time:     $(date '+%Y-%m-%d %H:%M:%S')"
echo "Duration:     ${HOURS}h ${MINUTES}m ${SECONDS}s"
echo ""
echo "Statistics:"
echo "  Total datasets:  ${TOTAL}"
echo "  ✓ Success:       ${SUCCESS} ($(awk "BEGIN {printf \"%.1f\", ${SUCCESS}*100/${TOTAL}}")%)"
echo "  ✗ Failed:        ${FAILED} ($(awk "BEGIN {printf \"%.1f\", ${FAILED}*100/${TOTAL}}")%)"
echo "  ⚠ Skipped:       ${SKIPPED} ($(awk "BEGIN {printf \"%.1f\", ${SKIPPED}*100/${TOTAL}}")%)"
echo ""

if [ ${SUCCESS} -gt 0 ]; then
    echo "✓ Successful datasets (${SUCCESS}):"
    for ds in "${SUCCESS_LIST[@]}"; do
        echo "  - ${ds}"
    done
    echo ""
fi

if [ ${FAILED} -gt 0 ]; then
    echo "✗ Failed datasets (${FAILED}):"
    for ds in "${FAILED_LIST[@]}"; do
        echo "  - ${ds}"
    done
    echo ""
    echo "Tip: Re-run script to retry failed datasets"
    echo ""
fi

if [ ${SKIPPED} -gt 0 ]; then
    echo "⚠ Skipped datasets (${SKIPPED}):"
    for ds in "${SKIPPED_LIST[@]}"; do
        echo "  - ${ds}"
    done
    echo ""
fi

echo "Results location: ${PROJECT_ROOT}/output/"
echo ""

# Exit với code 0 nếu có ít nhất 1 success, 1 nếu tất cả failed
if [ ${SUCCESS} -gt 0 ]; then
    exit 0
else
    exit 1
fi
