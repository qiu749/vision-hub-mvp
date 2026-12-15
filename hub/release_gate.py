"""Publication checks shared by automatic and manual pack creation."""
from contextlib import closing
import hashlib
from pathlib import Path

from core import pack_manager as pm, vision_engine as ve
from hub import db

REQUIRED = frozenset({'dead_led', 'extra_led', 'tilt', 'brightness'})
POLICY = 'full-cycle-7-v2'


def detected(result, kind, step=None):
    return result['overall'] == 'NG' and any(
        kind in d.get('kinds', ()) and (step is None or d['step'] == step) for d in result['defects']
    )


def digest(filename):
    sha = hashlib.sha256()
    with open(filename, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def report_fingerprint(base_path, sample_path, plugin, feedback_path=None):
    hashes = [POLICY, digest(base_path), digest(sample_path), hashlib.sha256(plugin.encode()).hexdigest()]
    if feedback_path:
        hashes.append(digest(feedback_path))
    return hashlib.sha256('|'.join(hashes).encode()).hexdigest()


def require_report(proposal):
    if proposal['status'] != 'pending':
        raise ValueError('仅可发布待审核提案')
    if not proposal['guard_passed']:
        raise ValueError(proposal.get('guard_error') or '回归失败或缺项，禁止发布')
    keys = REQUIRED | ({'fp_eliminate'} if proposal.get('fp_video_id') else set())
    cases = proposal['matrix']
    if not keys.issubset(row['key'] for row in cases) or any(row.get('passed') is not True for row in cases):
        raise ValueError('回归失败或缺项，禁止发布')
    with closing(db.get_conn()) as conn:
        row = conn.execute('SELECT * FROM packs WHERE id=?', (proposal['base_pack_id'],)).fetchone()
        fp = conn.execute('SELECT filepath FROM videos WHERE id=? AND model_code=?',
                          (proposal.get('fp_video_id'), proposal['model_code'])).fetchone()
    if not row or (row['model_code'], row['version'], row['status']) != (proposal['model_code'], proposal['base_version'], 'published'):
        raise ValueError('提案基础版本已过期，请重新生成')
    if proposal.get('fp_video_id') and not fp:
        raise ValueError('原反馈样本已缺失')
    fingerprint = report_fingerprint(row['zip_path'], golden(row['model_code']),
                                     proposal['plugin_code'], fp['filepath'] if fp else None)
    if any(case.get('fingerprint') != fingerprint for case in cases):
        raise ValueError('回归报告已过期或缺少样本指纹，请复测')


def golden(model):
    with closing(db.get_conn()) as conn:
        row = conn.execute("SELECT filepath FROM videos WHERE model_code=? AND video_type='golden' ORDER BY id DESC LIMIT 1", (model,)).fetchone()
    if not row or not Path(row['filepath']).is_file():
        raise ValueError('缺少该料号的有效良品视频，禁止发布')
    return row['filepath']


def require_pack(path, model, *, allow_retest=True):
    if not Path(path).is_file():
        raise ValueError('算法包文件缺失')
    sample = golden(model)
    before = (digest(path), digest(sample))
    key = (before[0], model, before[1], POLICY)
    with closing(db.get_conn()) as conn:
        proof = conn.execute(
            """SELECT checked_at FROM pack_validations
               WHERE pack_digest=? AND model_code=? AND sample_digest=? AND policy=?""", key
        ).fetchone()
    if proof:
        return before
    if not allow_retest:
        raise ValueError('未找到匹配当前包和样板的验证记录，请在中枢重新验证')
    loaded = pm.load_algorithm_pack_zip(path)
    if loaded['manifest']['model_code'] != model or loaded['params'].get('disable_color_check'):
        raise ValueError('料号不一致或颜色检查已关闭')
    frames, fps = ve.load_video_frames(sample, target_w=loaded['vfull'].shape[1])
    for case, expected in [('normal','PASS'),('tilt','PASS'),('brightness','PASS'),
                           ('dead_led','NG'),('extra_led','NG'),('color_shift','NG'),('swap_order','NG')]:
        res = pm.run_pack_inspection(loaded, frames, fps, simulate_tilt=case=='tilt',
                                     simulate_defect=case if case not in ('normal','tilt') else None)
        if res['overall'] != expected or (expected == 'NG' and not detected(res, case)):
            raise ValueError(f'{case} 测试未通过，请重新检查样板和参数')
    if before != (digest(path), digest(golden(model))):
        raise ValueError('校验过程中算法包或样板发生变化')
    with closing(db.get_conn()) as conn, conn:
        conn.execute(
            """INSERT OR IGNORE INTO pack_validations
               (pack_digest, model_code, sample_digest, policy, checked_at) VALUES (?,?,?,?,?)""",
            (*key, db.now_str()),
        )
    return before
