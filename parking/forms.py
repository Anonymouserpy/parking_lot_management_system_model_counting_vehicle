"""Forms for the custom Admin management pages."""

from django import forms
from django.contrib.auth import get_user_model
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError
from django.db.models import Q

from .models import ParkingLot, UserProfile

User = get_user_model()


class ParkingLotForm(forms.ModelForm):
    class Meta:
        model = ParkingLot
        fields = [
            'name', 'location', 'camera_source', 'total_spaces',
        ]
        widgets = {
            'name': forms.TextInput(attrs={'placeholder': 'e.g. Main Lot'}),
            'location': forms.TextInput(attrs={'placeholder': 'e.g. Ground Floor'}),
            'camera_source': forms.TextInput(
                attrs={'placeholder': 'e.g. http://192.168.100.184:8080/video'}
            ),
            'total_spaces': forms.NumberInput(attrs={'min': 0, 'step': 1}),
        }
        help_texts = {
            'camera_source': 'Stream URL or camera index for this lot only. Leave empty if no camera.',
            'total_spaces': 'How many parking spaces this lot has. Used for capacity counts.',
        }

    def clean_name(self):
        name = (self.cleaned_data.get('name') or '').strip()
        if not name:
            raise ValidationError('Name is required.')
        return name



class UserForm(forms.ModelForm):
    """Create or edit an Admin / Staff account (not a Django superuser)."""

    role = forms.ChoiceField(choices=UserProfile.ROLE_CHOICES)
    phone_number = forms.CharField(max_length=30, required=False)
    assigned_lots = forms.ModelMultipleChoiceField(
        queryset=ParkingLot.objects.order_by('name'),
        required=False,
        widget=forms.CheckboxSelectMultiple,
        help_text='For Staff only. Leave all unchecked to allow all lots.',
    )
    password1 = forms.CharField(
        label='Password',
        required=False,
        widget=forms.PasswordInput(render_value=False),
        help_text='Required for a new user. Leave empty to keep the current password.',
    )
    password2 = forms.CharField(
        label='Confirm password',
        required=False,
        widget=forms.PasswordInput(render_value=False),
    )

    class Meta:
        model = User
        fields = ['username', 'first_name', 'last_name', 'email', 'is_active']
        widgets = {
            'email': forms.EmailInput(),
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.is_create = not (self.instance and self.instance.pk)
        if not self.is_create:
            profile = getattr(self.instance, 'profile', None)
            if profile is not None:
                self.fields['role'].initial = profile.role
                self.fields['phone_number'].initial = profile.phone_number
                self.fields['assigned_lots'].initial = list(
                    profile.assigned_lots.values_list('pk', flat=True)
                )
        if self.is_create:
            self.fields['password1'].required = True
            self.fields['password2'].required = True
            self.fields['password1'].help_text = 'At least 8 characters.'
        self.fields['username'].help_text = 'Required. Letters, digits and @/./+/-/_ only.'

    def clean_username(self):
        username = (self.cleaned_data.get('username') or '').strip()
        if not username:
            raise ValidationError('Username is required.')
        qs = User.objects.filter(username__iexact=username)
        if self.instance and self.instance.pk:
            qs = qs.exclude(pk=self.instance.pk)
        if qs.exists():
            raise ValidationError('This username is already used.')
        return username

    def clean(self):
        cleaned = super().clean()
        p1 = cleaned.get('password1') or ''
        p2 = cleaned.get('password2') or ''
        if p1 or p2:
            if p1 != p2:
                self.add_error('password2', 'The two passwords do not match.')
            else:
                try:
                    validate_password(p1, self.instance)
                except ValidationError as exc:
                    self.add_error('password1', exc)
        elif self.is_create:
            self.add_error('password1', 'Password is required for a new user.')
        return cleaned

    def save(self, commit=True):
        user = super().save(commit=False)
        role = self.cleaned_data.get('role') or UserProfile.ROLE_STAFF
        password = self.cleaned_data.get('password1')
        if password:
            user.set_password(password)
        # Never change Django admin flags of an existing superuser.
        # Custom accounts are never Django superusers or Django staff.
        if not user.is_superuser:
            user.is_staff = False
            user.is_superuser = False
        if commit:
            user.save()
            # Keep superusers separate: do not create a profile for them.
            if not user.is_superuser:
                profile, _ = UserProfile.objects.get_or_create(user=user)
                profile.role = role
                profile.phone_number = (self.cleaned_data.get('phone_number') or '').strip()
                profile.save()
                profile.assigned_lots.set(self.cleaned_data.get('assigned_lots') or [])
        return user
