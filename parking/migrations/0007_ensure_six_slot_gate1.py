from django.db import migrations


def ensure_six_slots(apps, schema_editor):
    """Add the missing S6 (row 2, column 3) to 2x3 lots that stop at S5."""
    ParkingLot = apps.get_model('parking', 'ParkingLot')
    ParkingSpace = apps.get_model('parking', 'ParkingSpace')
    for lot in ParkingLot.objects.all():
        spaces = list(ParkingSpace.objects.filter(lot=lot))
        cells = {(s.row_number, s.column_index): s for s in spaces}
        if (2, 3) in cells or (2, 2) not in cells:
            continue
        labels = {s.slot_label for s in spaces}
        if not {'S1', 'S2', 'S3', 'S4', 'S5'}.issubset(labels):
            continue
        max_id = (
            ParkingSpace.objects.order_by('-space_id')
            .values_list('space_id', flat=True).first() or 0
        )
        ParkingSpace.objects.create(
            space_id=max_id + 1,
            lot=lot,
            space_name='Slot S6',
            slot_label='S6',
            row_number=2,
            column_index=3,
            roi_coords='',
            is_active=True,
        )


class Migration(migrations.Migration):

    dependencies = [
        ('parking', '0006_remove_parkingspace_camera_source'),
    ]

    operations = [
        migrations.RunPython(ensure_six_slots, migrations.RunPython.noop),
    ]
