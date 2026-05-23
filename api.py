import os
import uuid
import subprocess
import shutil
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, BackgroundTasks, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import time

app = FastAPI(title="Wav2Lip 数字人API", version="1.0.0")

# 允许跨域（让前端和后台都能调用）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 配置
BASE_DIR = Path(__file__).parent
INPUT_DIR = BASE_DIR / "api_inputs"
OUTPUT_DIR = BASE_DIR / "api_outputs"
CHECKPOINT_PATH = BASE_DIR / "checkpoints" / "wav2lip_gan.pth"

# 创建目录
INPUT_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# 存储任务状态
tasks = {}

class TaskStatus(BaseModel):
    task_id: str
    status: str  # pending, processing, completed, failed
    video_url: Optional[str] = None
    message: Optional[str] = None

def run_wav2lip(video_path: str, audio_path: str, output_path: str, task_id: str):
    """调用 Wav2Lip 生成视频"""
    try:
        tasks[task_id]["status"] = "processing"
        
        cmd = [
            "python", str(BASE_DIR / "inference.py"),
            "--checkpoint_path", str(CHECKPOINT_PATH),
            "--face", video_path,
            "--audio", audio_path,
            "--outfile", output_path,
            "--resize_factor", "2"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        
        if result.returncode == 0 and Path(output_path).exists():
            tasks[task_id]["status"] = "completed"
            tasks[task_id]["video_url"] = f"/download/{task_id}"
            tasks[task_id]["message"] = "生成成功"
        else:
            tasks[task_id]["status"] = "failed"
            tasks[task_id]["message"] = f"生成失败: {result.stderr[:200]}"
            
    except subprocess.TimeoutExpired:
        tasks[task_id]["status"] = "failed"
        tasks[task_id]["message"] = "处理超时（超过300秒）"
    except Exception as e:
        tasks[task_id]["status"] = "failed"
        tasks[task_id]["message"] = str(e)

@app.post("/generate", response_model=TaskStatus)
async def generate_video(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(..., description="人物视频文件（MP4格式）"),
    audio: UploadFile = File(..., description="驱动音频文件（WAV或MP3格式）")
):
    """
    生成数字人视频
    - 上传人物视频和驱动音频
    - 返回 task_id，用于查询结果
    """
    # 验证文件格式
    if not video.filename.endswith(('.mp4', '.mov', '.avi')):
        raise HTTPException(400, "视频格式仅支持 mp4, mov, avi")
    if not audio.filename.endswith(('.wav', '.mp3', '.m4a')):
        raise HTTPException(400, "音频格式仅支持 wav, mp3, m4a")
    
    # 生成任务ID
    task_id = str(uuid.uuid4())[:8]
    
    # 保存文件
    video_path = INPUT_DIR / f"{task_id}_video.mp4"
    audio_path = INPUT_DIR / f"{task_id}_audio.wav"
    output_path = OUTPUT_DIR / f"{task_id}_output.mp4"
    
    with open(video_path, "wb") as f:
        shutil.copyfileobj(video.file, f)
    with open(audio_path, "wb") as f:
        shutil.copyfileobj(audio.file, f)
    
    # 初始化任务状态
    tasks[task_id] = {
        "status": "pending",
        "video_path": str(video_path),
        "audio_path": str(audio_path),
        "output_path": str(output_path)
    }
    
    # 后台处理
    background_tasks.add_task(run_wav2lip, str(video_path), str(audio_path), str(output_path), task_id)
    
    return TaskStatus(task_id=task_id, status="pending", message="任务已提交，请稍后查询")

@app.get("/task/{task_id}", response_model=TaskStatus)
async def get_task_status(task_id: str):
    """查询任务状态"""
    if task_id not in tasks:
        raise HTTPException(404, "任务不存在")
    
    task = tasks[task_id]
    return TaskStatus(
        task_id=task_id,
        status=task["status"],
        video_url=task.get("video_url"),
        message=task.get("message")
    )

@app.get("/download/{task_id}")
async def download_video(task_id: str):
    """下载生成的视频"""
    if task_id not in tasks:
        raise HTTPException(404, "任务不存在")
    
    task = tasks[task_id]
    if task["status"] != "completed":
        raise HTTPException(400, "视频尚未生成完成")
    
    output_path = Path(task["output_path"])
    if not output_path.exists():
        raise HTTPException(404, "视频文件不存在")
    
    return FileResponse(
        output_path,
        media_type="video/mp4",
        filename=f"{task_id}_output.mp4"
    )

@app.get("/health")
async def health_check():
    """健康检查"""
    return {"status": "ok", "message": "Wav2Lip API 服务运行中"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)