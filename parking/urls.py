from django.urls import path
from . import views

urlpatterns = [
    # API endpoints
    path('api/parking/layout/', views.api_layout, name='parking_layout'),
    path('api/lot/<int:lot_id>/status/', views.api_lot_status, name='api_lot_status'),
    path('api/lot/<int:lot_id>/camera-status/', views.api_lot_camera_status, name='api_lot_camera_status'),

    # Login / logout
    path('login/', views.login_view, name='login'),
    path('logout/', views.logout_view, name='logout'),

    # Custom Admin management pages (Admin role only)
    path('manage/lots/', views.manage_lots, name='manage_lots'),
    path('manage/lots/add/', views.lot_create, name='lot_create'),
    path('manage/lots/<int:lot_id>/edit/', views.lot_edit, name='lot_edit'),
    path('manage/lots/<int:lot_id>/delete/', views.lot_delete, name='lot_delete'),

    path('manage/users/', views.manage_users, name='manage_users'),
    path('manage/users/add/', views.user_create, name='user_create'),
    path('manage/users/<int:user_id>/edit/', views.user_edit, name='user_edit'),
    path('manage/users/<int:user_id>/deactivate/', views.user_deactivate, name='user_deactivate'),
    path('manage/users/<int:user_id>/delete/', views.user_delete, name='user_delete'),

    # Summary report pages
    path('reports/', views.reports, name='reports'),
    path('reports/export/', views.report_export_csv, name='report_export_csv'),

    # Per-lot dashboard and live camera stream
    path('lot/<int:lot_id>/', views.dashboard, name='lot_detail'),
    path('lot/<int:lot_id>/camera/', views.lot_camera, name='lot_camera_page'),
    path('camera/<int:lot_id>/', views.lot_camera, name='lot_camera'),
    path('camera/', views.camera_stream, name='camera_stream'),

    # Dashboard (all lots selector, default first lot)
    path('', views.dashboard, name='dashboard'),
]
