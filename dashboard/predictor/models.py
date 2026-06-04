from django.db import models

class PredictionLog(models.Model):
    timestamp = models.DateTimeField(auto_now_add=True)
    prediction = models.CharField(max_length=50)
    emergency = models.BooleanField(default=False)

    def __str__(self):
        return f"{self.timestamp.strftime('%H:%M:%S')} - {self.prediction} ({'⚠️ Emergency' if self.emergency else 'OK'})"
