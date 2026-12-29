"""Role-based access control decorators for the parking app."""

from functools import wraps

from django.contrib import messages
from django.contrib.auth.views import redirect_to_login
from django.core.exceptions import PermissionDenied
from django.shortcuts import redirect

from .models import is_guard, is_system_admin


def role_required(*roles):
    """Allow only the given roles ('admin', 'staff').

    - Anonymous users go to the login page.
    - Logged-in users with the wrong role get a 403 page.
    """
    allowed = {str(role).lower() for role in roles}

    def decorator(view_func):
        @wraps(view_func)
        def _wrapped(request, *args, **kwargs):
            if not request.user.is_authenticated:
                return redirect_to_login(request.get_full_path())
            user = request.user
            # A Django superuser always has full access.
            if user.is_superuser:
                return view_func(request, *args, **kwargs)
            is_admin = is_system_admin(user)
            is_staff_role = is_guard(user)
            allowed_admin = 'admin' in allowed and is_admin
            allowed_staff = 'staff' in allowed and is_staff_role
            if not (allowed_admin or allowed_staff):
                raise PermissionDenied('You do not have access to this page.')
            return view_func(request, *args, **kwargs)
        return _wrapped
    return decorator


def admin_required(view_func):
    """Allow only Admin users (superuser or profile role 'admin')."""
    return role_required('admin')(view_func)


def staff_required(view_func):
    """Allow only Staff / Security Guard users."""
    return role_required('staff')(view_func)


def admin_or_redirect(view_func):
    """Allow only Admin users. Staff go back to the dashboard."""

    @wraps(view_func)
    def _wrapped(request, *args, **kwargs):
        if not request.user.is_authenticated:
            return redirect_to_login(request.get_full_path())
        # A Django superuser always has full access.
        if request.user.is_superuser:
            return view_func(request, *args, **kwargs)
        if not is_system_admin(request.user):
            messages.error(request, 'Admin access only. You were sent to the dashboard.')
            return redirect('dashboard')
        return view_func(request, *args, **kwargs)
    return _wrapped
