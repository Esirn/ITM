from continue_transpose_after_authorized_paper_edit_20261104 import eligible


def test_only_exact_authorized_paper_hash_failure_qualifies():
    permitted={'intro':'new_digest','abstract':'author_digest'}
    failure=dict(status='failed',failure=dict(type='AssertionError',message='intro'))
    assert eligible(failure,{'intro':'new_digest'},permitted)
    assert not eligible(failure,{'intro':'later_unrecorded_digest'},permitted)
    assert not eligible(failure,{'weights':'changed_digest'},permitted)
    assert not eligible(failure,{},permitted)
    assert not eligible(dict(status='failed',failure=dict(type='TimeoutError',message='intro')),{'intro':'new_digest'},permitted)
    assert not eligible(dict(status='running'),{'intro':'new_digest'},permitted)
