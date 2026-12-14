"""LAPUP v2: provisional orbital opportunities, NOT actual pixel acquisitions.
Run: python 2.predict_overpass_v2.py
Dependencies: skyfield numpy pandas matplotlib requests tzdata
"""
from pathlib import Path
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import json
import math
import requests
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from skyfield.api import Loader, EarthSatellite, wgs84
from skyfield.framelib import itrs

LATITUDE, LONGITUDE, ALTITUDE_M = 38.283, 21.783, 48.0
LOCAL_TZ = ZoneInfo('Europe/Athens')
UTC = timezone.utc
PREDICTION_DAYS = 7  # calendar days including today; weekdays only
MAX_SZA = 80.0
WINDOW_MIN = 30
VZA_WARNING = 45.0
MAX_TLE_AGE_DAYS = 3
CACHE_HOURS = 12
URL = 'https://celestrak.org/NORAD/elements/gp.php'
# rule: angle (degrees), asymmetric (left/right km), or profile (km).
# SLSTR limits are approximate near-nadir limits, not dual-view coverage.
# PACE multi-angle and tilted viewing geometries are NOT modelled.
MISSIONS = {
    'NOAA-20': (43013, '#2166ac', [('VIIRS', 'AOD', 'angle', 56.28)]),
    'NOAA-21': (54234, '#1b7837', [('VIIRS', 'AOD', 'angle', 56.28)]),
    'Aqua': (27424, '#d95f02', [('MODIS', 'AOD', 'angle', 55.0)]),
    'Sentinel-3A': (41335, '#7955b6', [('SLSTR', 'AOD candidate', 'asymmetric', (935,450))]),
    'Sentinel-3B': (43437, '#be79c5', [('SLSTR', 'AOD candidate', 'asymmetric', (935,450))]),
    'Sentinel-5P': (42969, '#008c95', [('TROPOMI', 'NO2 / O3 / UVAI / ALH', 'angle', 54.0)]),
    'EarthCARE': (59908, '#b67c25', [('MSI', 'Aerosol / cloud context', 'asymmetric', (115,35)),
                                  ('ATLID', 'Aerosol profiles', 'profile', 25.0)]),
    'PACE': (58928, '#be4965', [('OCI', 'AOD candidate', 'angle', 56.5),
                             ('HARP2', 'Aerosol polarimetry', 'angle', 47.0),
                             ('SPEXone', 'Aerosol polarimetry', 'angle', 4.5)]),
}
BASE = Path(__file__).resolve().parent
ORBIT = BASE / 'orbital_data'
OUT = BASE / 'csv_outputs'
PLOTS = BASE / 'plots'
WEB = BASE / 'website'
for directory in (ORBIT, OUT, PLOTS, WEB):
    directory.mkdir(exist_ok=True, parents=True)


def unit(v):
    return v / np.linalg.norm(v)


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1, 1))))


def parse_tle(raw, name, cat, ts):
    lines = raw.splitlines()
    a = next((s for s in lines if s.startswith('1 ')), '')
    b = next((s for s in lines if s.startswith('2 ')), '')
    if not a or not b or int(a[2:7]) != cat or int(b[2:7]) != cat:
        raise ValueError('Missing or mismatched TLE')
    return EarthSatellite(a, b, name, ts)


def load_satellite(name, cat, ts, now):
    cache = ORBIT / f'{name.lower()}_{cat}.tle'
    def checked(raw):
        sat = parse_tle(raw, name, cat, ts)
        age = abs((now - sat.epoch.utc_datetime()).total_seconds()) / 86400
        if age > MAX_TLE_AGE_DAYS:
            raise ValueError(f'TLE too old: {age:.2f} days')
        return sat
    if cache.exists() and now.timestamp() - cache.stat().st_mtime < CACHE_HOURS * 3600:
        try:
            return checked(cache.read_text())
        except Exception:
            pass
    try:
        response = requests.get(URL, params={'CATNR':cat,'FORMAT':'TLE'}, timeout=30)
        response.raise_for_status()
        sat = checked(response.text)
        cache.write_text(response.text, encoding='utf-8')
        return sat
    except Exception as exc:
        if cache.exists():
            print(f'  Download failed; checking cache: {exc}')
            return checked(cache.read_text())
        raise


def geometry(sat, station, t):
    # All track vectors in the rotating Earth-fixed frame (ITRS).
    pos = sat.at(t)
    r = pos.frame_xyz(itrs).km
    sub = wgs84.subpoint_of(pos)
    foot = sub.at(t).frame_xyz(itrs).km
    site = station.at(t).frame_xyz(itrs).km
    # Direction of travel from neighbouring WGS84 ground-track points.
    def ground(tt):
        return wgs84.subpoint_of(sat.at(tt)).at(tt).frame_xyz(itrs).km
    dt = 2 / 86400
    before, after = ground(t-dt), ground(t+dt)
    lat, lon = np.radians([sub.latitude.degrees, sub.longitude.degrees])
    up = np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    forward = after - before
    forward = unit(forward - np.dot(forward,up)*up)
    left = unit(np.cross(up,forward))
    # Great-circle surface distance and direction projected onto track axes.
    # Spherical approximation to the WGS84 surface (not exact geodesics).
    a,b = unit(foot),unit(site)
    arc = math.atan2(np.linalg.norm(np.cross(a,b)),np.dot(a,b))
    tangent = b-np.dot(a,b)*a
    if np.linalg.norm(tangent) < 1e-12:
        cross,along = 0.0,0.0
    else:
        direction=unit(tangent)
        cross=6371.0088*arc*np.dot(direction,left)
        along=6371.0088*arc*np.dot(direction,forward)
    el, az, dist = (sat-station).at(t).altaz()
    return dict(scan_angle_deg=angle(foot-r,site-r),
                viewing_zenith_deg=90-float(el.degrees),
                satellite_elevation_deg=float(el.degrees),
                satellite_azimuth_deg=float(az.degrees),
                slant_range_km=float(dist.km),
                satellite_altitude_km=float(wgs84.height_of(pos).km),
                subsatellite_latitude=float(sub.latitude.degrees),
                subsatellite_longitude=float(sub.longitude.degrees),
                cross_track_km=float(cross), along_track_km=float(along),
                ground_distance_km=float(6371.0088*arc))


def coverage(rule, limit, g):
    x=g['cross_track_km']
    if rule=='angle':
        margin=limit-g['scan_angle_deg']
        return margin>=0,margin,'deg',margin<1,'Potential swath coverage'
    if rule=='asymmetric':
        left,right=limit
        margin=min(left-x,right+x)
        return margin>=0,margin,'km',margin<10,'Potential swath coverage'
    margin=limit-abs(x)
    return margin>=0,margin,'km',margin<5,('Close profiling opportunity' if abs(x)<=5 else 'Regional profiling opportunity')


def iso(dt):
    return dt.isoformat(timespec='seconds')


def main():
    now=datetime.now(UTC)
    today=now.astimezone(LOCAL_TZ).date()
    end=datetime.combine(today+timedelta(days=PREDICTION_DAYS),datetime.min.time(),tzinfo=LOCAL_TZ).astimezone(UTC)
    tag=now.astimezone(LOCAL_TZ).strftime('%Y%m%d_%H%M')
    loader=Loader(str(ORBIT)); ts=loader.timescale(); eph=loader('de421.bsp')
    station=wgs84.latlon(LATITUDE,LONGITUDE,elevation_m=ALTITUDE_M)
    observer=eph['earth']+station
    def sza(dt):
        alt,_,_=observer.at(ts.from_datetime(dt)).observe(eph['sun']).apparent().altaz()
        return 90-float(alt.degrees)
    def clip_window(center):
        start=max(now,center-timedelta(minutes=WINDOW_MIN))
        stop=center+timedelta(minutes=WINDOW_MIN)
        # Sample each second to locate usable daylight; no extrapolation.
        span=int((stop-start).total_seconds())
        if span<0: return None,None
        times=[start+timedelta(seconds=i) for i in range(0,span+1,10)]
        times=sorted(set(times+[center,stop]))
        arr=ts.from_datetimes(times)
        alt,_,_=observer.at(arr).observe(eph['sun']).apparent().altaz()
        valid=[d for d,a in zip(times,alt.degrees) if d>=start and 90-a<=MAX_SZA]
        return (valid[0],valid[-1]) if valid else (None,None)
    rows=[]; failures={}; counts={}; epochs={}
    for name,(cat,color,sensors) in MISSIONS.items():
        print(f'Processing {name} ...')
        pending=[]
        try:
            sat=load_satellite(name,cat,ts,now)
            epoch=sat.epoch.utc_datetime(); epochs[name]=iso(epoch)
            # Include padding so an ATLID delayed opportunity near the start is not lost.
            times,events=sat.find_events(station,ts.from_datetime(now-timedelta(minutes=2)),ts.from_datetime(end+timedelta(minutes=2)),altitude_degrees=0)
            for t,event in zip(times,events):
                if event!=1: continue
                base=t.utc_datetime()
                g=geometry(sat,station,t)
                for instrument,purpose,rule,limit in sensors:
                    ok,margin,units,edge,kind=coverage(rule,limit,g)
                    if not ok: continue
                    # ATLID points backwards ~3 degrees: near-surface acquisition
                    # occurs ~3 seconds after closest approach. Regional timing only.
                    dt=base+timedelta(seconds=3 if instrument=='ATLID' else 0)
                    if not now<=dt<end: continue
                    local=dt.astimezone(LOCAL_TZ)
                    if local.weekday()>=5: continue
                    solar=sza(dt)
                    if solar>MAX_SZA: continue
                    start,stop=clip_window(dt)
                    if start is None: continue
                    gg=geometry(sat,station,ts.from_datetime(dt)) if instrument=='ATLID' else g
                    warning=gg['viewing_zenith_deg']>VZA_WARNING
                    priority=('Regional' if instrument=='ATLID' and abs(g['cross_track_km'])>5 else
                              'High' if gg['viewing_zenith_deg']<=30 and not edge else
                              'Medium' if not warning and not edge else 'Low')
                    caveat='Closest-approach approximation; actual coverage unverified'
                    if name=='PACE': caveat+='; tilt and individual multi-angle views not modelled'
                    if instrument=='SLSTR': caveat+='; near-nadir only, not verified dual-view coverage'
                    if instrument=='ATLID': caveat+='; proximity only, not lidar footprint or station VZA'
                    pending.append(dict(station='LAPUP',date_local=local.date().isoformat(),day=local.strftime('%A'),
                        satellite=name,instrument=instrument,norad_id=cat,purpose=purpose,
                        overpass_utc=iso(dt),overpass_local=iso(local),
                        measurement_start_utc=iso(start),measurement_end_utc=iso(stop),
                        measurement_start_local=iso(start.astimezone(LOCAL_TZ)),measurement_end_local=iso(stop.astimezone(LOCAL_TZ)),
                        full_window_usable=(start<=dt-timedelta(minutes=WINDOW_MIN) and stop>=dt+timedelta(minutes=WINDOW_MIN)),
                        sza_deg=round(solar,3),**{k:round(v,5) for k,v in gg.items()},
                        coverage_rule=rule,coverage_margin=round(margin,3),coverage_margin_units=units,
                        coverage_category=kind,near_swath_edge=edge,high_vza_warning=warning,priority=priority,
                        tle_epoch_utc=iso(epoch),tle_age_at_run_days=round(abs((now-epoch).total_seconds())/86400,4),
                        prediction_from_epoch_days=round((dt-epoch).total_seconds()/86400,4),
                        prediction_status='Unverified',notes=caveat,actual_acquisition_utc='',satellite_aod_available='',microtops_measurements_taken=''))
            rows.extend(pending); counts[name]=len(pending)
            print(f'  {len(pending)} instrument opportunities')
        except Exception as exc:
            failures[name]=str(exc); print(f'  FAILED: {exc}')
    rows.sort(key=lambda r:(r['overpass_utc'],r['satellite'],r['instrument']))
    csv=OUT/f'LAPUP_overpasses_v2_{tag}.csv'
    # Do not silently overwrite the public dataset on a complete failure.
    if len(failures)==len(MISSIONS): raise SystemExit('All missions failed; no dashboard data updated.')
    cols=list(rows[0]) if rows else ['station','date_local','day','satellite','instrument','norad_id','purpose','overpass_utc','overpass_local','measurement_start_utc','measurement_end_utc','measurement_start_local','measurement_end_local','sza_deg','viewing_zenith_deg','prediction_status']
    pd.DataFrame(rows,columns=cols).to_csv(csv,index=False,encoding='utf-8-sig')
    payload=dict(version='2.0',station='LAPUP',latitude=LATITUDE,longitude=LONGITUDE,altitude_m=ALTITUDE_M,
                 timezone=str(LOCAL_TZ),generated_utc=iso(now),start_local=today.isoformat(),
                 end_local=(today+timedelta(days=PREDICTION_DAYS-1)).isoformat(),
                 status='partial' if failures else 'complete',failed_satellites=failures,counts=counts,
                 tle_epochs=epochs,notes='Provisional orbital opportunities; not confirmed acquisitions. Multiple instruments may share one pass.',overpasses=rows)
    temp=WEB/'overpasses.json.tmp'; temp.write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8'); temp.replace(WEB/'overpasses.json')
    lines=['LAPUP v2 | Predicted instrument opportunities',f'Generated: {iso(now)}',payload['notes'],f'Failed satellites: {failures or "None"}']
    days=[today+timedelta(days=i) for i in range(PREDICTION_DAYS) if (today+timedelta(days=i)).weekday()<5]
    for day in days:
        lines.extend(['',day.strftime('%A %d/%m/%Y')])
        group=[r for r in rows if r['date_local']==day.isoformat()]
        if not group: lines.append('  No predicted usable opportunities (check failures).')
        for r in group:
            fmt=lambda k: datetime.fromisoformat(r[k]).strftime('%H:%M:%S')
            lines.append(f"  {r['satellite']} / {r['instrument']} | {fmt('overpass_local')} local | {fmt('overpass_utc')} UTC | measure {fmt('measurement_start_local')}–{fmt('measurement_end_local')} | SZA {r['sza_deg']:.1f} | VZA {r['viewing_zenith_deg']:.1f} | {r['priority']} | {r['coverage_category']}")
    (OUT/f'LAPUP_schedule_v2_{tag}.txt').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines))
    fig,ax=plt.subplots(figsize=(14,max(5,len(days)*1.6)))
    # One row per satellite/instrument opportunity to avoid overlapping labels.
    y=0; ticks=[]; labels=[]; legend=set()
    hour=lambda k: (lambda d:d.hour+d.minute/60+d.second/3600)(datetime.fromisoformat(k))
    for day in days:
        group=[r for r in rows if r['date_local']==day.isoformat()]
        if not group:
            ticks.append(y); labels.append(day.strftime('%a %d/%m')+' — none'); y+=1
        for i,r in enumerate(group):
            color=MISSIONS[r['satellite']][1]
            x=hour(r['overpass_local']); a=hour(r['measurement_start_local']); b=hour(r['measurement_end_local'])
            ax.hlines(y,a,b,color=color,alpha=.4,linewidth=5)
            ax.scatter(x,y,color=color,marker='x' if r['high_vza_warning'] or r['near_swath_edge'] else 'o',label=r['satellite'] if r['satellite'] not in legend else None)
            legend.add(r['satellite']); ax.annotate(datetime.fromisoformat(r['overpass_local']).strftime('%H:%M'),(x,y),xytext=(5,4),textcoords='offset points',fontsize=8)
            ticks.append(y); labels.append(f"{day:%a %d/%m} | {r['satellite']} / {r['instrument']}"); y+=1
        y+=.6
    ax.set_yticks(ticks,labels,fontsize=8); ax.invert_yaxis(); ax.set_xlim(6,19)
    # Expand limits automatically if data lie outside default daytime display.
    if rows:
        ax.set_xlim(max(0,min(6,math.floor(min(hour(r['measurement_start_local']) for r in rows)))),min(24,max(19,math.ceil(max(hour(r['measurement_end_local']) for r in rows)))))
    lo,hi=ax.get_xlim(); ax.set_xticks(range(math.ceil(lo),math.floor(hi)+1)); ax.set_xticklabels([f'{h:02d}:00' for h in range(math.ceil(lo),math.floor(hi)+1)])
    ax.set_xlabel('Greek local time (Europe/Athens)'); ax.set_title('LAPUP – Predicted satellite instrument opportunities (v2)')
    ax.grid(axis='x',alpha=.25)
    fig.text(.5,.015,'Provisional coverage; × = high VZA or marginal coverage. Bars = usable measurement windows.'+(' INCOMPLETE: '+', '.join(failures) if failures else ''),ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.04,1,1)); fig.savefig(PLOTS/f'LAPUP_timetable_v2_{tag}.png',dpi=180,bbox_inches='tight'); plt.close(fig)
    print(f'\n{len(rows)} instrument opportunities; {len(set((r["satellite"],r["overpass_utc"]) for r in rows if r["instrument"]!="ATLID"))} distinct non-ATLID satellite/time combinations.')
    print(f'CSV: {csv}\nJSON: {WEB / "overpasses.json"}')
    print('Independent coverage and actual acquisition validation remain pending.')

if __name__=='__main__':
    main()
