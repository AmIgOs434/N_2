"""
AI Clip Creator - Обновленная версия
Автоматическое создание вертикальных видео (YouTube Shorts/TikTok/Reels)
с AI-анализом, умным трекингом и профессиональными субтитрами
"""

import os
import sys
import uuid
import json
import asyncio
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

# Импорт наших модулей
from youtube import download_youtube_video, get_youtube_metadata, YouTubeAuth, YouTubeUploader
from video_processor import VideoProcessor, ProcessingConfig, VideoMode, TrackingMode

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Базовые пути
BASE_DIR = Path(__file__).resolve().parent
WORK_DIR = BASE_DIR / "work"
OUT_DIR = BASE_DIR / "out"
PREVIEW_DIR = BASE_DIR / "preview"
STATIC_DIR = BASE_DIR / "static"
ASSETS_DIR = BASE_DIR / "assets"

logger.info(f"BASE_DIR: {BASE_DIR}")
logger.info(f"STATIC_DIR: {STATIC_DIR}")

# Создание необходимых директорий
for directory in [WORK_DIR, OUT_DIR, PREVIEW_DIR, STATIC_DIR, ASSETS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# OAuth директории
OAUTH_DIR = WORK_DIR / "oauth"
CLIENTS_DIR = OAUTH_DIR / "clients"
TOKENS_DIR = OAUTH_DIR / "tokens"
for d in [OAUTH_DIR, CLIENTS_DIR, TOKENS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Инициализация YouTube менеджеров
youtube_auth = YouTubeAuth(str(TOKENS_DIR), str(CLIENTS_DIR))
youtube_uploader = YouTubeUploader(youtube_auth)

# Инициализация FastAPI
app = FastAPI(
    title="AI Clip Creator",
    description="Автоматическое создание вертикальных видео",
    version="2.0.0"
)

# CORS для разработки
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Монтирование статических файлов
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/out", StaticFiles(directory=OUT_DIR), name="out")
app.mount("/preview", StaticFiles(directory=PREVIEW_DIR), name="preview")
app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")

# Глобальное состояние приложения
app_state = {
    "ws_clients": set(),
    "current_jobs": {},
    "settings": {},
}


# ==================== WebSocket управление ====================
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(f"WebSocket connected. Total: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        logger.info(f"WebSocket disconnected. Total: {len(self.active_connections)}")

    async def broadcast(self, message: dict):
        """Отправка сообщения всем подключенным клиентам"""
        dead_connections = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception as e:
                logger.error(f"Error broadcasting to client: {e}")
                dead_connections.append(connection)
        
        # Удаление мертвых соединений
        for conn in dead_connections:
            self.disconnect(conn)

    async def send_log(self, message: str, level: str = "info"):
        """Отправка лог-сообщения"""
        await self.broadcast({
            "type": "log",
            "level": level,
            "message": message,
            "timestamp": datetime.now().isoformat()
        })

    async def send_progress(self, job_id: str, current: int, total: int, message: str = ""):
        """Отправка прогресса выполнения задачи"""
        await self.broadcast({
            "type": "progress",
            "job_id": job_id,
            "current": current,
            "total": total,
            "message": message,
            "timestamp": datetime.now().isoformat()
        })


manager = ConnectionManager()


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        # Отправка начального состояния
        await websocket.send_json({
            "type": "init",
            "state": {
                "jobs": list(app_state["current_jobs"].values()),
                "settings": app_state["settings"]
            }
        })
        
        # Ожидание сообщений от клиента
        while True:
            data = await websocket.receive_json()
            # Обработка команд от клиента
            if data.get("type") == "ping":
                await websocket.send_json({"type": "pong"})
            
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        manager.disconnect(websocket)


# ==================== Основные маршруты ====================

@app.get("/", response_class=HTMLResponse)
async def index():
    """Главная страница"""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse(content="<h1>Error: index.html not found</h1><p>Path: " + str(index_file) + "</p>")
    
    with open(index_file, 'r', encoding='utf-8') as f:
        return HTMLResponse(content=f.read())


@app.get("/api/health")
async def health_check():
    """Проверка здоровья сервиса"""
    return {
        "status": "healthy",
        "version": "2.0.0",
        "timestamp": datetime.now().isoformat()
    }


@app.get("/api/settings")
async def get_settings():
    """Получение текущих настроек"""
    return {
        "success": True,
        "settings": app_state["settings"]
    }


@app.post("/api/settings")
async def update_settings(settings: dict):
    """Обновление настроек"""
    app_state["settings"].update(settings)
    await manager.broadcast({
        "type": "settings_updated",
        "settings": app_state["settings"]
    })
    return {
        "success": True,
        "settings": app_state["settings"]
    }


@app.get("/api/jobs")
async def get_jobs():
    """Получение списка задач"""
    return {
        "success": True,
        "jobs": list(app_state["current_jobs"].values())
    }


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    """Получение информации о конкретной задаче"""
    job = app_state["current_jobs"].get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "success": True,
        "job": job
    }


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    """Отмена задачи"""
    job = app_state["current_jobs"].get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    # Установка флага отмены
    job["status"] = "cancelled"
    job["cancelled_at"] = datetime.now().isoformat()
    
    await manager.send_log(f"Job {job_id} cancelled", "warning")
    await manager.broadcast({
        "type": "job_cancelled",
        "job_id": job_id
    })
    
    return {
        "success": True,
        "message": "Job cancelled"
    }


@app.get("/api/library")
async def get_library():
    """Получение библиотеки готовых видео"""
    videos = []
    
    if OUT_DIR.exists():
        for video_file in OUT_DIR.glob("*.mp4"):
            stat = video_file.stat()
            videos.append({
                "id": video_file.stem,
                "name": video_file.name,
                "path": str(video_file.relative_to(BASE_DIR)),
                "url": f"/out/{video_file.name}",
                "size": stat.st_size,
                "created_at": datetime.fromtimestamp(stat.st_ctime).isoformat(),
                "modified_at": datetime.fromtimestamp(stat.st_mtime).isoformat()
            })
    
    # Сортировка по дате создания (новые первые)
    videos.sort(key=lambda x: x["created_at"], reverse=True)
    
    return {
        "success": True,
        "videos": videos,
        "total": len(videos)
    }


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    """Загрузка видео файла"""
    try:
        # Генерация уникального имени
        file_id = str(uuid.uuid4())[:8]
        file_extension = Path(file.filename).suffix
        safe_filename = f"{file_id}_{file.filename}"
        
        upload_path = WORK_DIR / "uploads" / safe_filename
        upload_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Сохранение файла
        content = await file.read()
        upload_path.write_bytes(content)
        
        await manager.send_log(f"File uploaded: {safe_filename}")
        
        return {
            "success": True,
            "file_id": file_id,
            "filename": safe_filename,
            "path": str(upload_path.relative_to(BASE_DIR)),
            "size": len(content)
        }
        
    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Обработка видео ====================

@app.post("/api/process/url")
async def process_url(url: str = Form(...), settings: str = Form("{}")):
    """Обработка видео с YouTube URL"""
    try:
        settings_dict = json.loads(settings)
        
        # Генерация job_id
        job_id = str(uuid.uuid4())[:8]
        
        # Создаем задачу
        job = {
            "id": job_id,
            "status": "downloading",
            "source_type": "url",
            "source": url,
            "created_at": datetime.now().isoformat(),
            "progress": 0
        }
        
        app_state["current_jobs"][job_id] = job
        await manager.broadcast({"type": "job_created", "job": job})
        
        # Запускаем обработку в фоне
        asyncio.create_task(_process_video_job(job_id, url, "url", settings_dict))
        
        return {"success": True, "job_id": job_id}
        
    except Exception as e:
        logger.error(f"Process URL error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/process/file")
async def process_file(file: UploadFile = File(...), settings: str = Form("{}")):
    """Обработка загруженного файла"""
    try:
        settings_dict = json.loads(settings)
        
        # Сохраняем файл
        job_id = str(uuid.uuid4())[:8]
        upload_dir = WORK_DIR / "uploads"
        upload_dir.mkdir(exist_ok=True)
        
        file_path = upload_dir / f"{job_id}_{file.filename}"
        
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        # Создаем задачу
        job = {
            "id": job_id,
            "status": "processing",
            "source_type": "file",
            "source": str(file_path),
            "created_at": datetime.now().isoformat(),
            "progress": 0
        }
        
        app_state["current_jobs"][job_id] = job
        await manager.broadcast({"type": "job_created", "job": job})
        
        # Запускаем обработку
        asyncio.create_task(_process_video_job(job_id, str(file_path), "file", settings_dict))
        
        return {"success": True, "job_id": job_id}
        
    except Exception as e:
        logger.error(f"Process file error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


async def _process_video_job(
    job_id: str,
    source: str,
    source_type: str,
    settings: Dict[str, Any]
):
    """Фоновая обработка видео"""
    job = app_state["current_jobs"][job_id]
    
    try:
        # 1. Загрузка видео (если URL)
        if source_type == "url":
            await manager.send_log("Загрузка видео с YouTube...", "info")
            job["status"] = "downloading"
            await manager.broadcast({"type": "job_updated", "job": job})
            
            download_dir = WORK_DIR / "download"
            download_dir.mkdir(exist_ok=True)
            
            video_path = await asyncio.get_event_loop().run_in_executor(
                None,
                download_youtube_video,
                source,
                str(download_dir)
            )
            
            await manager.send_log(f"Видео скачано: {Path(video_path).name}", "success")
        else:
            video_path = source
        
        # 2. Подготовка конфигурации
        await manager.send_log("Подготовка конфигурации...", "info")
        
        # Получаем API ключ
        openai_key = os.getenv("OPENAI_API_KEY")
        if not openai_key:
            await manager.send_log("ВНИМАНИЕ: OpenAI API ключ не найден, AI-анализ будет отключен", "warning")
        
        config = ProcessingConfig(
            input_path=video_path,
            output_dir=str(OUT_DIR),
            mode=VideoMode[settings.get("content_mode", "DYNAMIC").upper()],
            tracking_mode=TrackingMode[settings.get("tracking_mode", "PERSON").upper()],
            
            output_width=int(settings.get("output_width", 1080)),
            output_height=int(settings.get("output_height", 1920)),
            
            whisper_model=settings.get("whisper_model", "base"),
            whisper_language=settings.get("whisper_language", "ru"),
            
            subtitle_font_size=int(settings.get("font_size", 56)),
            subtitle_position=float(settings.get("subtitle_position", 0.82)),
            
            max_segments=int(settings.get("max_segments", 5)),
            min_segment_duration=float(settings.get("min_segment_duration", 15.0)),
            max_segment_duration=float(settings.get("max_segment_duration", 60.0)),
            
            use_ai_analysis=bool(openai_key and settings.get("use_ai_analysis", True)),
            openai_api_key=openai_key
        )
        
        # 3. Обработка
        job["status"] = "processing"
        await manager.broadcast({"type": "job_updated", "job": job})
        await manager.send_log("Начинаем обработку видео...", "info")
        
        processor = VideoProcessor(config)
        
        # Progress callback
        async def progress_cb(message: str, current: int, total: int):
            job["progress"] = int((current / total) * 100) if total > 0 else 0
            await manager.send_progress(job_id, current, total, message)
            await manager.broadcast({"type": "job_updated", "job": job})
        
        # Запускаем обработку
        output_files = await processor.process(progress_callback=progress_cb)
        
        # 4. Завершение
        job["status"] = "completed"
        job["output_files"] = output_files
        job["completed_at"] = datetime.now().isoformat()
        
        await manager.send_log(f"✅ Обработка завершена! Создано {len(output_files)} клипов", "success")
        await manager.broadcast({"type": "job_completed", "job": job})
        
    except Exception as e:
        logger.error(f"Job {job_id} error: {e}", exc_info=True)
        job["status"] = "error"
        job["error"] = str(e)
        await manager.send_log(f"❌ Ошибка: {e}", "error")
        await manager.broadcast({"type": "job_error", "job": job})



# ==================== YouTube API ====================

@app.get("/api/youtube/metadata")
async def get_youtube_meta(url: str):
    """Получить метаданные YouTube видео"""
    try:
        metadata = await asyncio.get_event_loop().run_in_executor(
            None,
            get_youtube_metadata,
            url
        )
        return {"success": True, "metadata": metadata}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/youtube/upload_client")
async def upload_client_secret(file: UploadFile = File(...)):
    """Загрузка client_secret.json"""
    try:
        client_file = CLIENTS_DIR / file.filename
        
        with open(client_file, "wb") as f:
            content = await file.read()
            f.write(content)
        
        return {
            "success": True,
            "filename": file.filename,
            "path": str(client_file)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/youtube/clients")
async def list_clients():
    """Список client_secret файлов"""
    clients = [f.name for f in CLIENTS_DIR.glob("*.json")]
    return {"success": True, "clients": clients}


@app.post("/api/youtube/add_account")
async def add_youtube_account(
    client_file: str = Form(...),
    label: str = Form(None)
):
    """Добавить YouTube аккаунт через OAuth"""
    try:
        client_path = CLIENTS_DIR / client_file
        
        if not client_path.exists():
            raise HTTPException(status_code=404, detail="Client file not found")
        
        # OAuth flow в отдельном потоке
        account = await asyncio.get_event_loop().run_in_executor(
            None,
            youtube_auth.add_account,
            str(client_path),
            label
        )
        
        await manager.send_log(f"Аккаунт добавлен: {account['channel_title']}", "success")
        
        return {"success": True, "account": account}
        
    except Exception as e:
        logger.error(f"Add account error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/youtube/accounts")
async def list_accounts():
    """Список YouTube аккаунтов"""
    try:
        accounts = []
        for token_file in TOKENS_DIR.glob("*.json"):
            account_id = token_file.stem
            try:
                info = youtube_auth.get_channel_info(account_id)
                if info.get('ok'):
                    accounts.append({
                        "id": account_id,
                        "channel_id": info['channel_id'],
                        "title": info['title'],
                        "subscribers": info.get('subscriber_count', 0)
                    })
            except Exception as e:
                logger.warning(f"Failed to get info for {account_id}: {e}")
        
        return {"success": True, "accounts": accounts}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/youtube/upload")
async def upload_to_youtube(
    account_id: str = Form(...),
    video_path: str = Form(...),
    title: str = Form(...),
    description: str = Form(""),
    tags: str = Form(""),
    privacy: str = Form("private")
):
    """Загрузить видео на YouTube"""
    try:
        # Проверяем путь к видео
        if video_path.startswith("/out/"):
            full_path = OUT_DIR / video_path.replace("/out/", "")
        else:
            full_path = Path(video_path)
        
        if not full_path.exists():
            raise HTTPException(status_code=404, detail="Video not found")
        
        # Парсим теги
        tags_list = [t.strip() for t in tags.split(",") if t.strip()]
        
        await manager.send_log(f"Загрузка на YouTube: {title}", "info")
        
        # Загружаем видео
        result = await asyncio.get_event_loop().run_in_executor(
            None,
            youtube_uploader.upload_short,
            account_id,
            str(full_path),
            title,
            description,
            tags_list,
            privacy,
            False,  # made_for_kids
            None  # publish_at
        )
        
        await manager.send_log(f"Видео загружено: {result['video_id']}", "success")
        
        return {"success": True, "result": result}
        
    except Exception as e:
        logger.error(f"Upload error: {e}")
        await manager.send_log(f"Ошибка загрузки: {e}", "error")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/youtube/video_status/{video_id}")
async def check_video_status(video_id: str, account_id: str):
    """Проверить статус обработки видео на YouTube"""
    try:
        status = youtube_uploader.get_video_status(account_id, video_id)
        return {"success": True, "status": status}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    
    logger.info("Starting AI Clip Creator v2.0")
    logger.info(f"Base directory: {BASE_DIR}")
    
    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=9000,
        reload=True,
        log_level="info"
    )