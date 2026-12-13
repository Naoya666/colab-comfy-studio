"""Lightweight application exception types shared by API and background workers."""

from __future__ import annotations


class APIError(Exception):
    def __init__(self, code, message, status=422, retryable=False, detail=None):
        self.code, self.message, self.status, self.retryable, self.detail = (
            code,
            message,
            status,
            retryable,
            detail,
        )
