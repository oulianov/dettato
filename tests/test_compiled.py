import torch


def test_compiled_network_matches_the_network(tmp_path):
    """Ahead-of-time compiled segments give the network's heads and taps, also for a song's odd last batch of one window."""
    from dettato.transcriber.compiled import compile_network, load_compiled
    from dettato.transcriber.model import LaneNet

    torch.manual_seed(0)
    net = LaneNet(c=16, mid=8, gru_hidden=8).eval()
    for p in net.parameters():                        # the residual gains start at zero, which would hide the blocks
        p.data.add_(0.02 * torch.randn_like(p))
    n = 16000
    compile_network(net, str(tmp_path / "net.pt2"), n)
    compiled = load_compiled(net, str(tmp_path / "net.pt2"))
    for batch in (2, 1):
        audio, taps, taps_ref = 0.1 * torch.randn(batch, n), {}, {}
        with torch.no_grad():
            out, ref = compiled(audio, taps), net(audio, taps_ref)
        for got, want in ((out, ref), (taps, taps_ref)):
            assert set(got) == set(want)
            for k in want:
                assert torch.allclose(got[k], want[k], atol=1e-4)
