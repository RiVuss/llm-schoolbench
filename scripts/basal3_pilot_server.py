"""Small startup graph grid for single-question Basal 3.0 pilot requests.

Pinned to basal-engine 3.0.3. Uses original graph sizes and unchanged model
weights/attention, but changes the startup capture grid. Record this profile
when reporting timings; it is not the stock server startup configuration.
"""

def main():
    from basal.engine import GraphBackend
    GraphBackend.COMPACT_LENS = [128, 256, 512, 1024, 2048]
    GraphBackend.LLAMA_FLAT_READS = [8]
    from basal.server import main as serve
    serve()

if __name__ == '__main__':
    main()
