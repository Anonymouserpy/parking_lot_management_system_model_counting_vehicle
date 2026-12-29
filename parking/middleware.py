"""Session separation and admin access middleware.

The custom site uses the default ``sessionid`` cookie.
Django Admin uses a separate ``admin_sessionid`` cookie.
Both sites can be open in the same browser without mixing logins.
"""

import time
from importlib import import_module

from django.conf import settings
from django.contrib import messages
from django.contrib.sessions.middleware import SessionMiddleware
from django.shortcuts import redirect
from django.utils.cache import patch_vary_headers
from django.utils.http import http_date


ADMIN_SESSION_COOKIE_NAME = 'admin_sessionid'
ADMIN_PREFIX = '/admin/'


class AdminSessionMiddleware(SessionMiddleware):
    """Use a separate session cookie for Django Admin paths.

    ``/admin/...`` reads and writes ``admin_sessionid``.
    All other paths read and write ``settings.SESSION_COOKIE_NAME``.
    """

    def _cookie_name(self, request):
        if request.path.startswith(ADMIN_PREFIX):
            return ADMIN_SESSION_COOKIE_NAME
        return settings.SESSION_COOKIE_NAME

    def process_request(self, request):
        cookie_name = self._cookie_name(request)
        session_key = request.COOKIES.get(cookie_name)
        request.session = self.SessionStore(session_key)

    def process_response(self, request, response):
        try:
            accessed = request.session.accessed
            modified = request.session.modified
            empty = request.session.is_empty()
        except AttributeError:
            return response

        cookie_name = self._cookie_name(request)
        need_vary_cookie = False

        if cookie_name in request.COOKIES and empty:
            response.delete_cookie(
                cookie_name,
                path=settings.SESSION_COOKIE_PATH,
                domain=settings.SESSION_COOKIE_DOMAIN,
                samesite=settings.SESSION_COOKIE_SAMESITE,
            )
            need_vary_cookie = True
        else:
            need_vary_cookie = accessed
            if (modified or settings.SESSION_SAVE_EVERY_REQUEST) and not empty:
                if request.session.get_expire_at_browser_close():
                    max_age = None
                    expires = None
                else:
                    max_age = request.session.get_expiry_age()
                    expires = http_date(time.time() + max_age)
                if response.status_code < 500:
                    request.session.save()
                    response.set_cookie(
                        cookie_name,
                        request.session.session_key,
                        max_age=max_age,
                        expires=expires,
                        domain=settings.SESSION_COOKIE_DOMAIN,
                        path=settings.SESSION_COOKIE_PATH,
                        secure=settings.SESSION_COOKIE_SECURE or None,
                        httponly=settings.SESSION_COOKIE_HTTPONLY or None,
                        samesite=settings.SESSION_COOKIE_SAMESITE,
                    )
                    need_vary_cookie = True

        if need_vary_cookie:
            patch_vary_headers(response, ('Cookie',))
        return response


def _has_custom_session_login(request):
    """Return True when the default custom session cookie holds a login."""
    session_key = request.COOKIES.get(settings.SESSION_COOKIE_NAME)
    if not session_key:
        return False
    engine = import_module(settings.SESSION_ENGINE)
    session = engine.SessionStore(session_key)
    try:
        return bool(session.get('_auth_user_id'))
    except Exception:
        return False


class AdminSuperuserOnlyMiddleware:
    """Block non-superusers from Django Admin with a clean redirect.

    Django Admin login still accepts only active superusers (see the custom
    AdminAuthenticationForm in parking/admin.py).
    """

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        path = request.path
        if path.startswith(ADMIN_PREFIX) and not (
            path.startswith('/admin/login/') or path.startswith('/admin/jsi18n/')
        ):
            user = getattr(request, 'user', None)
            if user is not None and user.is_authenticated:
                if not user.is_superuser:
                    messages.error(request, 'Superuser access only. Use /admin/login/ with a superuser account.')
                    return redirect('login')
            elif _has_custom_session_login(request):
                messages.error(request, 'Superuser access only. Use /admin/login/ with a superuser account.')
                return redirect('login')
        return self.get_response(request)
