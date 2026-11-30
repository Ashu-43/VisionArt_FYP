from django.contrib import admin
from django.urls import path
from .views import analyze_artwork, health_check

urlpatterns = [
    path('admin/', admin.site.urls),
    path('health/', health_check),
    path('analyze/', analyze_artwork),
]
