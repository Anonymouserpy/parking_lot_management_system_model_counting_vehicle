from django import forms
from django.contrib import admin
from django.contrib.auth import get_user_model
from django.contrib.auth.admin import UserAdmin
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError

from .models import LotOccupancyLog, ParkingLot, UserProfile

User = get_user_model()


class SuperuserFullAccessMixin:
    """Django superusers always get full CRUD access in Django Admin."""

    def has_view_permission(self, request, obj=None):
        if getattr(request.user, 'is_superuser', False):
            return True
        return super().has_view_permission(request, obj)

    def has_add_permission(self, request, obj=None):
        if getattr(request.user, 'is_superuser', False):
            return True
        return super().has_add_permission(request, obj)

    def has_change_permission(self, request, obj=None):
        if getattr(request.user, 'is_superuser', False):
            return True
        return super().has_change_permission(request, obj)

    def has_delete_permission(self, request, obj=None):
        if getattr(request.user, 'is_superuser', False):
            return True
        return super().has_delete_permission(request, obj)


@admin.register(ParkingLot)
class ParkingLotAdmin(SuperuserFullAccessMixin, admin.ModelAdmin):
    list_display = (
        'name', 'location', 'camera_source', 'total_spaces',
        'occupied_count', 'available_count', 'last_detected_at',
    )
    search_fields = ('name', 'location', 'camera_source')
    list_filter = ('location',)
    readonly_fields = (
        'occupied_count', 'available_count', 'last_detected_at',
    )
    fields = (
        'name', 'location', 'camera_source', 'total_spaces',
        'occupied_count', 'available_count', 'last_detected_at',
    )

    @admin.display(description='Available')
    def available_count(self, obj):
        return obj.available_count


@admin.register(LotOccupancyLog)
class LotOccupancyLogAdmin(SuperuserFullAccessMixin, admin.ModelAdmin):
    list_display = (
        'lot', 'occupied_count', 'available_count', 'raw_count',
        'status', 'confidence', 'detected_at',
    )
    list_filter = ('status', 'lot')
    search_fields = ('lot__name',)
    readonly_fields = ('detected_at',)
    date_hierarchy = 'detected_at'


class UserProfileInline(SuperuserFullAccessMixin, admin.StackedInline):
    model = UserProfile
    fk_name = 'user'
    extra = 0
    max_num = 1
    can_delete = False
    fields = ('role', 'phone_number', 'assigned_lots')
    filter_horizontal = ('assigned_lots',)
    verbose_name = 'Parking role'
    verbose_name_plural = 'Parking role'


admin.site.unregister(User)


@admin.register(User)
class CustomUserAdmin(SuperuserFullAccessMixin, UserAdmin):
    inlines = [UserProfileInline]
    list_display = ('username', 'email', 'parking_role', 'phone_number', 'is_active', 'is_staff')
    list_filter = UserAdmin.list_filter + ('profile__role',)

    def get_queryset(self, request):
        return super().get_queryset(request).select_related('profile')

    @admin.display(description='Role')
    def parking_role(self, obj):
        if obj.is_superuser:
            return 'Django superuser (admin site)'
        profile = getattr(obj, 'profile', None)
        return profile.get_role_display() if profile else 'Staff / Security Guard'

    @admin.display(description='Phone')
    def phone_number(self, obj):
        profile = getattr(obj, 'profile', None)
        return profile.phone_number if profile else ''


class UserProfileAdminForm(forms.ModelForm):
    """Create or edit a custom account from Django Admin.

    Passwords are never stored on UserProfile. They are hashed into
    auth_user.password with User.set_password().
    """

    username = forms.CharField(max_length=150, required=True)
    password = forms.CharField(
        label='Password',
        required=False,
        widget=forms.PasswordInput(render_value=False),
        help_text='Required for a new account. Leave blank to keep the current password.',
    )
    is_active = forms.BooleanField(label='Active', required=False, initial=True)

    class Meta:
        model = UserProfile
        fields = ['username', 'password', 'is_active', 'role', 'phone_number', 'assigned_lots']

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.is_create = not (self.instance and self.instance.pk)
        if not self.is_create and self.instance.user_id:
            self.fields['username'].initial = self.instance.user.username
            self.fields['is_active'].initial = self.instance.user.is_active
        else:
            self.fields['is_active'].initial = True
        if self.is_create:
            self.fields['password'].required = True

    def clean_username(self):
        username = (self.cleaned_data.get('username') or '').strip()
        if not username:
            raise ValidationError('Username is required.')
        qs = User.objects.filter(username__iexact=username)
        if not self.is_create and self.instance.user_id:
            qs = qs.exclude(pk=self.instance.user_id)
        if qs.exists():
            raise ValidationError('This username is already used.')
        return username

    def clean_password(self):
        raw_password = self.cleaned_data.get('password') or ''
        if self.is_create and not raw_password:
            raise ValidationError('Password is required for a new account.')
        if raw_password:
            tmp_user = self.instance.user if (not self.is_create and self.instance.user_id) else User()
            tmp_user.username = self.cleaned_data.get('username') or getattr(tmp_user, 'username', '')
            try:
                validate_password(raw_password, tmp_user)
            except ValidationError as exc:
                raise ValidationError(exc.messages)
        return raw_password

    def save(self, commit=True):
        profile = super().save(commit=False)
        is_existing = bool(self.instance.pk and self.instance.user_id)
        user = self.instance.user if is_existing else User()
        username = self.cleaned_data['username']
        raw_password = self.cleaned_data.get('password') or ''
        user.username = username
        user.is_active = bool(self.cleaned_data.get('is_active'))
        # Custom accounts are never Django superusers or Django staff.
        user.is_staff = False
        user.is_superuser = False
        if raw_password:
            user.set_password(raw_password)
        user.save()
        profile.user = user
        if not is_existing:
            # The User post_save signal already made a blank profile; reuse it.
            auto_profile = UserProfile.objects.filter(user=user).first()
            if auto_profile is not None:
                profile.pk = auto_profile.pk
                profile._state.adding = False
        if commit:
            profile.save()
            self.save_m2m()
        return profile


@admin.register(UserProfile)
class UserProfileAdmin(SuperuserFullAccessMixin, admin.ModelAdmin):
    form = UserProfileAdminForm
    list_display = ('username_display', 'role', 'assigned_lot_names', 'is_active_display')
    list_filter = ('role', 'assigned_lots')
    search_fields = ('user__username', 'user__email', 'phone_number')
    filter_horizontal = ('assigned_lots',)
    actions = ['delete_superuser_profiles']

    @admin.display(description='Username', ordering='user__username')
    def username_display(self, obj):
        return obj.user.username

    @admin.display(description='Active', boolean=True, ordering='user__is_active')
    def is_active_display(self, obj):
        return obj.user.is_active

    @admin.display(description='Assigned lots')
    def assigned_lot_names(self, obj):
        return ', '.join(lot.name for lot in obj.assigned_lots.all()) or 'All lots'

    @admin.action(description='Delete profiles of Django superusers')
    def delete_superuser_profiles(self, request, queryset):
        count, _ = queryset.filter(user__is_superuser=True).delete()
        self.message_user(request, f'Deleted {count} superuser profile record(s).')


# Django Admin login accepts superusers only.
from django.contrib.admin.forms import AdminAuthenticationForm


class SuperuserAdminAuthenticationForm(AdminAuthenticationForm):
    def confirm_login_allowed(self, user):
        super().confirm_login_allowed(user)
        if not user.is_superuser:
            raise ValidationError(
                'Superuser access only. Use a superuser account at /admin/login/.',
                code='not_superuser',
            )


admin.site.login_form = SuperuserAdminAuthenticationForm
