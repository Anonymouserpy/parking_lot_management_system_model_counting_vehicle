from django.db import migrations


def ensure_gate_capacities(apps, schema_editor):
    """Keep the default demo lots usable without ParkingSpace rows."""
    ParkingLot = apps.get_model('parking', 'ParkingLot')
    defaults = {'GATE 1': 6, 'GATE 2': 8}
    for name, capacity in defaults.items():
        lot = ParkingLot.objects.filter(name__iexact=name).first()
        if lot is not None and not lot.total_spaces:
            lot.total_spaces = capacity
            lot.save(update_fields=['total_spaces'])


class Migration(migrations.Migration):

    dependencies = [
        ('parking', '0008_parkinglot_last_detected_at_and_more'),
    ]

    operations = [
        migrations.RunPython(ensure_gate_capacities, migrations.RunPython.noop),
    ]
