from django.conf import settings
from django.db import models
from django.db.models.signals import post_save
from django.dispatch import receiver
import json


class ParkingLot(models.Model):
    name = models.CharField(max_length=100, unique=True)
    location = models.CharField(max_length=255, blank=True)
    camera_source = models.CharField(
        max_length=255,
        blank=True,
        help_text='RTSP/HTTP stream URL or camera index (e.g. http://192.168.100.184:8080/video)'
    )
    total_spaces = models.PositiveIntegerField(
        default=0,
        help_text='Number of parking spaces in this lot. Used for capacity counts.',
    )
    occupied_count = models.PositiveIntegerField(
        default=0,
        help_text='Current number of occupied spaces detected by the camera.',
    )
    last_detected_at = models.DateTimeField(null=True, blank=True)
    class Meta:
        verbose_name = 'Parking Lot'
        verbose_name_plural = 'Parking Lots'
        ordering = ['name']

    def __str__(self):
        return self.name

    @property
    def occupied(self):
        """Occupied count clamped to total_spaces."""
        return min(max(0, int(self.occupied_count or 0)), int(self.total_spaces or 0))

    @property
    def available_count(self):
        return max(0, int(self.total_spaces or 0) - self.occupied)

    def get_camera_source(self):
        return (self.camera_source or '').strip()


class ParkingSpace(models.Model):
    """DEPRECATED. Kept only so old database rows stay readable.

    Parking lots now use total_spaces capacity and do not create or require
    individual ParkingSpace records. Do not use this model in new code.
    """
    space_id = models.IntegerField(primary_key=True)
    lot = models.ForeignKey(
        ParkingLot,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='spaces'
    )
    space_name = models.CharField(max_length=100)
    slot_label = models.CharField(
        max_length=10,
        blank=True,
        help_text='Short label for the UI, e.g. A1, A2'
    )
    row_number = models.PositiveIntegerField(
        default=1,
        help_text='Row in the physical layout (1 = top row, 2 = next row, ...)'
    )
    column_index = models.PositiveIntegerField(
        default=1,
        help_text='Position of the slot inside its row, left to right (starts at 1)'
    )
    roi_coords = models.TextField(
        blank=True,
        default='',
        help_text='Optional JSON list of [x, y] points, e.g. [[100,200],[400,200],[400,500],[100,500]]. '
                  'Leave empty to use the row/column grid.'
    )
    is_active = models.BooleanField(default=True)

    class Meta:
        verbose_name = 'Parking Space'
        verbose_name_plural = 'Parking Spaces'
        ordering = ['row_number', 'column_index', 'space_id']

    def __str__(self):
        label = self.slot_label or self.space_name
        return f"Space {self.space_id} - {label}"

    def get_roi(self):
        """Return optional ROI points as a list of [x, y] pairs (empty if unset)."""
        if not self.roi_coords:
            return []
        try:
            data = json.loads(self.roi_coords)
        except (ValueError, TypeError):
            return []
        return data if isinstance(data, list) else []

    def get_camera_source(self):
        """Return the camera source of this space's ParkingLot only."""
        if self.lot_id and self.lot:
            return (self.lot.camera_source or '').strip()
        return ''

    def update_status(self, new_status, confidence=None):
        """
        Update the current occupancy status and log it only if it changed.
        Valid statuses: 'occupied' or 'vacant'
        """
        if new_status not in ('occupied', 'vacant'):
            raise ValueError("Status must be 'occupied' or 'vacant'")

        current, created = CurrentStatus.objects.get_or_create(
            space=self,
            defaults={'status': 'vacant'}
        )

        changed = current.status != new_status
        current.status = new_status
        current.save()

        if changed:
            OccupancyLog.objects.create(
                space=self,
                status=new_status,
                confidence=confidence
            )
        return changed


class CurrentStatus(models.Model):
    """DEPRECATED per-space status. See LotOccupancyLog for lot-level history."""
    STATUS_CHOICES = [
        ('occupied', 'Occupied'),
        ('vacant', 'Vacant'),
    ]

    space = models.OneToOneField(
        ParkingSpace,
        on_delete=models.CASCADE,
        primary_key=True,
        related_name='current_status'
    )
    status = models.CharField(
        max_length=10,
        choices=STATUS_CHOICES,
        default='vacant'
    )
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = 'Current Status'
        verbose_name_plural = 'Current Statuses'

    def __str__(self):
        return f"{self.space.space_name}: {self.status}"


class OccupancyLog(models.Model):
    """DEPRECATED per-space log. Lot-level changes use LotOccupancyLog."""
    space = models.ForeignKey(
        ParkingSpace,
        on_delete=models.CASCADE,
        related_name='logs'
    )
    status = models.CharField(
        max_length=10,
        choices=CurrentStatus.STATUS_CHOICES
    )
    confidence = models.FloatField(null=True, blank=True)
    detected_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        verbose_name = 'Occupancy Log'
        verbose_name_plural = 'Occupancy Logs'
        ordering = ['-detected_at']

    def __str__(self):
        return f"{self.space.space_name} -> {self.status} ({self.detected_at})"


class LotOccupancyLog(models.Model):
    """Log one lot-level occupancy count change (capacity-based monitoring)."""
    STATUS_CHOICES = [
        ('occupied', 'Occupied'),
        ('vacant', 'Vacant'),
    ]

    lot = models.ForeignKey(
        ParkingLot,
        on_delete=models.CASCADE,
        related_name='occupancy_logs',
    )
    occupied_count = models.PositiveIntegerField(default=0)
    available_count = models.PositiveIntegerField(default=0)
    raw_count = models.PositiveIntegerField(default=0)
    status = models.CharField(max_length=10, choices=STATUS_CHOICES, default='vacant')
    confidence = models.FloatField(null=True, blank=True)
    detected_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        verbose_name = 'Lot Occupancy Log'
        verbose_name_plural = 'Lot Occupancy Logs'
        ordering = ['-detected_at']

    def __str__(self):
        return f"{self.lot.name}: {self.occupied_count} occupied ({self.detected_at})"


class UserProfile(models.Model):
    ROLE_ADMIN = 'admin'
    ROLE_STAFF = 'staff'
    ROLE_GUARD = 'staff'  # Old name kept for compatibility.
    ROLE_CHOICES = [
        (ROLE_ADMIN, 'Admin'),
        (ROLE_STAFF, 'Staff / Security Guard'),
    ]

    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name='profile',
    )
    role = models.CharField(
        max_length=10,
        choices=ROLE_CHOICES,
        default=ROLE_STAFF,
        help_text='Admin can manage lots, spaces, and users. Staff can only monitor.',
    )
    phone_number = models.CharField(max_length=30, blank=True, default='')
    assigned_lots = models.ManyToManyField(
        ParkingLot,
        blank=True,
        related_name='assigned_guards',
        help_text='Lots this user can monitor. Leave empty to allow all lots.',
    )

    class Meta:
        verbose_name = 'User Profile'
        verbose_name_plural = 'User Profiles'

    def __str__(self):
        return f"{self.user.username} ({self.get_role_display()})"

    @property
    def is_guard(self):
        return self.role == self.ROLE_STAFF and not self.user.is_superuser

    @property
    def is_staff_role(self):
        return self.is_guard

    @property
    def is_system_admin(self):
        return self.user.is_superuser or self.role == self.ROLE_ADMIN

    @property
    def role_label(self):
        return 'ADMIN' if self.is_system_admin else 'STAFF'


def set_account_password(user, raw_password):
    """Hash and save a password with Django's password hasher."""
    if not raw_password:
        raise ValueError('Password is required.')
    user.set_password(raw_password)
    user.save(update_fields=['password'])
    return user


def get_user_profile(user):
    """Return the UserProfile for a user. Creates one if it is missing.

    Superuser accounts use Django Admin only and never get a UserProfile.
    """
    if not user or not user.is_authenticated:
        return None
    if user.is_superuser:
        return None
    profile, _ = UserProfile.objects.get_or_create(user=user)
    return profile


def is_system_admin(user):
    if not user or not user.is_authenticated:
        return False
    if user.is_superuser:
        return True
    profile = get_user_profile(user)
    return bool(profile and profile.role == UserProfile.ROLE_ADMIN)


def is_guard(user):
    """True for a Staff / Security Guard user (not an Admin)."""
    if not user or not user.is_authenticated:
        return False
    if is_system_admin(user):
        return False
    return True


def is_staff_user(user):
    """Alias for is_guard: Staff / Security Guard role."""
    return is_guard(user)


def visible_lots_for(user):
    """Return the ParkingLot queryset this user may monitor."""
    if is_system_admin(user):
        return ParkingLot.objects.all()
    profile = get_user_profile(user)
    if profile is None:
        return ParkingLot.objects.none()
    assigned = profile.assigned_lots.all()
    if assigned.exists():
        return assigned
    return ParkingLot.objects.all()


@receiver(post_save, sender=settings.AUTH_USER_MODEL)
def create_user_profile(sender, instance, created, **kwargs):
    """Create a UserProfile for custom Admin / Staff accounts only.

    Django superusers use Django Admin only and must not have a UserProfile.
    is_superuser and is_staff are never changed here.
    """
    if instance.is_superuser:
        return
    UserProfile.objects.get_or_create(user=instance)
