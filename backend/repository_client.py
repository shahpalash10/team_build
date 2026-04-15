import logging
import os
from datetime import datetime
from typing import Any, Dict, Optional

from aiohttp import ClientSession, ClientTimeout

logger = logging.getLogger(__name__)


DEFAULT_REPOSITORY_URL = None


class RepositoryClient:
    def __init__(self, base_url: Optional[str], default_url: Optional[str] = DEFAULT_REPOSITORY_URL):
        candidate = base_url or default_url
        candidate = candidate.strip() if candidate else None
        if candidate and candidate.lower() in {'0', 'false', 'off', 'disable'}:
            candidate = None
        self.base_url = candidate.rstrip('/') if candidate else None
        self.enabled = bool(self.base_url)
        self.timeout = ClientTimeout(total=3)

        if self.enabled:
            logger.info(f"📁 Repository client enabled: {self.base_url}")
        else:
            logger.info("📁 Repository client disabled (REPOSITORY_SERVICE_URL not set)")

    async def create_session(self, payload: Dict[str, Any]):
        logger.info(f"🔔 create_session called for {payload.get('sessionId')}")
        return await self._post('/sessions', payload)

    async def post_metrics(self, session_id: str, payload: Dict[str, Any]):
        return await self._post(f'/sessions/{session_id}/metrics', payload)

    async def post_voice_metrics(self, session_id: str, payload: Dict[str, Any]):
        return await self._post(f'/sessions/{session_id}/voice-metrics', payload)

    async def complete_session(self, session_id: str, payload: Dict[str, Any]):
        logger.info(f"🔔 complete_session called for {session_id}")
        return await self._post(f'/sessions/{session_id}/complete', payload)

    async def _post(self, path: str, payload: Dict[str, Any]):
        if not self.enabled:
            return False

        url = f"{self.base_url}{path}"
        try:
            async with ClientSession(timeout=self.timeout) as session:
                async with session.post(url, json=payload) as response:
                    if response.status >= 300:
                        text = await response.text()
                        logger.warning(f"Repository POST {url} failed ({response.status}): {text}")
                        return False
                    return True
        except Exception as exc:
            logger.debug(f"Repository POST {url} error: {exc}")
            return False
