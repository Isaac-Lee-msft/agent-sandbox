// Copyright 2025 The Kubernetes Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package main

import (
	"context"
	"encoding/pem"
	"errors"
	"fmt"
	"io"
	"maps"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"k8s.io/client-go/rest"
)

// connTrackingServer is an HTTP/2-enabled TLS test server that records which
// client connection (RemoteAddr) served each request.
type connTrackingServer struct {
	srv *httptest.Server

	mu          sync.Mutex
	reqsPerConn map[string]int
}

func newConnTrackingServer(t *testing.T) *connTrackingServer {
	t.Helper()
	cts := &connTrackingServer{reqsPerConn: map[string]int{}}
	cts.srv = httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		cts.mu.Lock()
		cts.reqsPerConn[r.RemoteAddr]++
		cts.mu.Unlock()
		w.WriteHeader(http.StatusOK)
	}))
	cts.srv.EnableHTTP2 = true
	cts.srv.StartTLS()
	t.Cleanup(cts.srv.Close)
	return cts
}

func (c *connTrackingServer) restConfig() *rest.Config {
	caPEM := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: c.srv.Certificate().Raw})
	return &rest.Config{
		Host:            c.srv.URL,
		TLSClientConfig: rest.TLSClientConfig{CAData: caPEM},
	}
}

func (c *connTrackingServer) snapshot() map[string]int {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make(map[string]int, len(c.reqsPerConn))
	maps.Copy(out, c.reqsPerConn)
	return out
}

// countingDialer wraps the standard dialer and counts TCP dials.
func countingDialer(dials *atomic.Int64) dialFunc {
	return func(ctx context.Context, network, address string) (net.Conn, error) {
		dials.Add(1)
		return (&net.Dialer{}).DialContext(ctx, network, address)
	}
}

func TestConfigureAPIConnectionsDefaultIsNoop(t *testing.T) {
	cfg := &rest.Config{Host: "https://example.invalid"}
	if err := configureAPIConnections(cfg, 1); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if cfg.WrapTransport != nil {
		t.Error("connections=1 must not install a WrapTransport (stock behavior must be preserved)")
	}
	if cfg.Dial != nil {
		t.Error("connections=1 must not set a custom dialer")
	}
}

func TestConfigureAPIConnectionsRejectsInvalid(t *testing.T) {
	for _, n := range []int{0, -1} {
		if err := configureAPIConnections(&rest.Config{Host: "https://example.invalid"}, n); err == nil {
			t.Errorf("connections=%d: expected error, got nil", n)
		}
	}
}

func TestConfigureAPIConnectionsRejectsCustomDialOrTransport(t *testing.T) {
	cfg := &rest.Config{Host: "https://example.invalid"}
	cfg.Dial = (&net.Dialer{}).DialContext
	if err := configureAPIConnections(cfg, 2); err == nil {
		t.Error("expected error for config with custom Dial")
	}
	cfg2 := &rest.Config{Host: "https://example.invalid", Transport: http.DefaultTransport}
	if err := configureAPIConnections(cfg2, 2); err == nil {
		t.Error("expected error for config with custom Transport")
	}
}

func TestConfigureAPIConnectionsRejectsPresetWrapTransport(t *testing.T) {
	cfg := &rest.Config{Host: "https://example.invalid"}
	cfg.WrapTransport = func(rt http.RoundTripper) http.RoundTripper { return rt }
	if err := configureAPIConnections(cfg, 2); err == nil {
		t.Error("expected error for config with pre-set WrapTransport (sharding would silently replace it)")
	}
}

// TestShardingCreatesNDistinctConnections verifies the core claim: with
// --api-connections=N, exactly N distinct TCP connections are dialed, all
// speak HTTP/2, requests are distributed round-robin across them, and the
// original config object is not mutated beyond WrapTransport.
func TestShardingCreatesNDistinctConnections(t *testing.T) {
	const shardCount = 4
	const requests = 32

	server := newConnTrackingServer(t)
	cfg := server.restConfig()

	var dials atomic.Int64
	if err := configureAPIConnectionsWithDialer(cfg, shardCount, countingDialer(&dials)); err != nil {
		t.Fatalf("configureAPIConnectionsWithDialer: %v", err)
	}
	if cfg.Dial != nil {
		t.Fatal("sharding must not set Dial on the original config (only on shard copies)")
	}

	httpClient, err := rest.HTTPClientFor(cfg)
	if err != nil {
		t.Fatalf("rest.HTTPClientFor: %v", err)
	}

	// Sequential requests: round-robin is deterministic and a shard never
	// dials twice (its connection is established by the prior request).
	for i := range requests {
		resp, err := httpClient.Get(fmt.Sprintf("%s/probe/%d", server.srv.URL, i))
		if err != nil {
			t.Fatalf("request %d: %v", i, err)
		}
		resp.Body.Close()
		if resp.ProtoMajor != 2 {
			t.Fatalf("request %d: expected HTTP/2, got %s (watches must keep HTTP/2 semantics)", i, resp.Proto)
		}
	}

	if got := dials.Load(); got != shardCount {
		t.Errorf("expected exactly %d TCP dials (one per shard), got %d", shardCount, got)
	}
	perConn := server.snapshot()
	if len(perConn) != shardCount {
		t.Errorf("expected %d distinct client connections at the server, got %d: %v", shardCount, len(perConn), perConn)
	}
	for addr, n := range perConn {
		if n != requests/shardCount {
			t.Errorf("connection %s served %d requests, expected exactly %d (round-robin)", addr, n, requests/shardCount)
		}
	}
}

// TestIsolatedWatchClientUsesOwnConnection verifies that the dedicated
// cache/watch client dials its own connection, distinct from all write
// shards, even when built from the same rest.Config.
func TestIsolatedWatchClientUsesOwnConnection(t *testing.T) {
	const shardCount = 2

	server := newConnTrackingServer(t)
	cfg := server.restConfig()

	// Order mirrors main.go: isolated watch client first, then sharding.
	var watchDials atomic.Int64
	watchClient, err := newIsolatedHTTPClientWithDialer(cfg, countingDialer(&watchDials))
	if err != nil {
		t.Fatalf("newIsolatedHTTPClientWithDialer: %v", err)
	}

	var shardDials atomic.Int64
	if err := configureAPIConnectionsWithDialer(cfg, shardCount, countingDialer(&shardDials)); err != nil {
		t.Fatalf("configureAPIConnectionsWithDialer: %v", err)
	}
	shardedClient, err := rest.HTTPClientFor(cfg)
	if err != nil {
		t.Fatalf("rest.HTTPClientFor: %v", err)
	}

	// Drive the write shards, then the watch client.
	for i := range 2 * shardCount {
		resp, err := shardedClient.Get(server.srv.URL + "/write")
		if err != nil {
			t.Fatalf("sharded request %d: %v", i, err)
		}
		resp.Body.Close()
	}
	writeConns := server.snapshot()

	for i := range 3 {
		resp, err := watchClient.Get(server.srv.URL + "/watch")
		if err != nil {
			t.Fatalf("watch request %d: %v", i, err)
		}
		resp.Body.Close()
		if resp.ProtoMajor != 2 {
			t.Fatalf("watch request %d: expected HTTP/2, got %s", i, resp.Proto)
		}
	}

	if got := watchDials.Load(); got != 1 {
		t.Errorf("expected the watch client to dial exactly 1 dedicated connection, got %d", got)
	}
	if got := shardDials.Load(); got != shardCount {
		t.Errorf("expected %d write-shard dials, got %d", shardCount, got)
	}

	allConns := server.snapshot()
	if len(allConns) != shardCount+1 {
		t.Errorf("expected %d total connections (shards + dedicated watch), got %d: %v", shardCount+1, len(allConns), allConns)
	}
	// The watch connection must be one no write shard ever used.
	watchConns := 0
	for addr := range allConns {
		if _, usedByWrites := writeConns[addr]; !usedByWrites {
			watchConns++
		}
	}
	if watchConns != 1 {
		t.Errorf("expected exactly 1 connection exclusive to the watch client, got %d", watchConns)
	}
}

func TestConfigureAPIConnectionsRejectsNegativeMaxConcurrentStreams(t *testing.T) {
	cfg := &rest.Config{Host: "https://example.invalid"}
	if err := configureAPIConnectionsWithOptions(cfg, 2, apiConnectionOptions{maxConcurrentStreams: -1}); err == nil {
		t.Error("expected error for a negative stream cap")
	}
}

func TestMaxConcurrentStreamsWithOneConnection(t *testing.T) {
	cfg := &rest.Config{Host: "https://example.invalid"}
	if err := configureAPIConnectionsWithOptions(cfg, 1, apiConnectionOptions{maxConcurrentStreams: 100}); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if cfg.WrapTransport == nil {
		t.Error("a stream cap with one connection must install a dedicated, capped connection")
	}
}

// streamLimitedServer is an HTTP/2 TLS test server that advertises
// SETTINGS_MAX_CONCURRENT_STREAMS=maxStreams, holds every /hold request open
// until releaseAll, and records the requests in flight and the client
// connections (RemoteAddr) that carried them.
type streamLimitedServer struct {
	srv     *httptest.Server
	release chan struct{}
	once    sync.Once

	mu          sync.Mutex
	inFlight    int
	maxInFlight int
	reqsPerConn map[string]int
}

func newStreamLimitedServer(t *testing.T, maxStreams int) *streamLimitedServer {
	t.Helper()
	s := &streamLimitedServer{release: make(chan struct{}), reqsPerConn: map[string]int{}}
	s.srv = httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hold := r.URL.Path == "/hold"
		s.mu.Lock()
		s.reqsPerConn[r.RemoteAddr]++
		if hold {
			s.inFlight++
			s.maxInFlight = max(s.maxInFlight, s.inFlight)
		}
		s.mu.Unlock()
		if hold {
			select {
			case <-s.release:
			case <-r.Context().Done():
			}
			s.mu.Lock()
			s.inFlight--
			s.mu.Unlock()
		}
		w.WriteHeader(http.StatusOK)
	}))
	s.srv.EnableHTTP2 = true
	s.srv.Config.HTTP2 = &http.HTTP2Config{MaxConcurrentStreams: maxStreams}
	s.srv.StartTLS()
	t.Cleanup(func() {
		s.releaseAll()
		s.srv.Close()
	})
	return s
}

func (s *streamLimitedServer) restConfig() *rest.Config {
	caPEM := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: s.srv.Certificate().Raw})
	return &rest.Config{Host: s.srv.URL, TLSClientConfig: rest.TLSClientConfig{CAData: caPEM}}
}

func (s *streamLimitedServer) releaseAll() { s.once.Do(func() { close(s.release) }) }

func (s *streamLimitedServer) state() (inFlight, maxInFlight, conns int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.inFlight, s.maxInFlight, len(s.reqsPerConn)
}

// saturation is what connectionsUnderSaturation measured.
type saturation struct {
	dials       int64 // TCP dials, warm-up included
	conns       int   // client connections the server saw
	maxInFlight int   // most requests the server held at once
}

// connectionsUnderSaturation shards a client over `shards` connections with
// the given stream cap (0: none), dials each with a warm-up request, then
// sends `requests` concurrent requests that the server holds open, more than
// shards x streams. It measures while the server holds as many requests as the
// client lets through (all of them without a cap, shards x cap with one), and
// checks that every request completes once released.
func connectionsUnderSaturation(t *testing.T, shards, streams, requests, streamCap int) saturation {
	t.Helper()
	server := newStreamLimitedServer(t, streams)
	cfg := server.restConfig()
	var dialed atomic.Int64
	opts := apiConnectionOptions{maxConcurrentStreams: streamCap, dial: countingDialer(&dialed)}
	if err := configureAPIConnectionsWithOptions(cfg, shards, opts); err != nil {
		t.Fatalf("configureAPIConnectionsWithOptions: %v", err)
	}
	client, err := rest.HTTPClientFor(cfg)
	if err != nil {
		t.Fatalf("rest.HTTPClientFor: %v", err)
	}

	// Warm-up: one request per shard dials its connection and receives the
	// server's SETTINGS, as a running controller's connections have.
	for i := range shards {
		resp, err := client.Get(server.srv.URL + "/warm")
		if err != nil {
			t.Fatalf("warm-up request %d: %v", i, err)
		}
		_ = resp.Body.Close()
		if resp.ProtoMajor != 2 {
			t.Fatalf("warm-up request %d: expected HTTP/2, got %s", i, resp.Proto)
		}
	}
	if got := dialed.Load(); got != int64(shards) {
		t.Fatalf("after warm-up: expected %d dials, got %d", shards, got)
	}

	var wg sync.WaitGroup
	errs := make(chan error, requests)
	for range requests {
		wg.Go(func() {
			resp, err := client.Get(server.srv.URL + "/hold")
			if err != nil {
				errs <- err
				return
			}
			_, _ = io.Copy(io.Discard, resp.Body)
			_ = resp.Body.Close()
		})
	}

	want := requests
	if streamCap > 0 {
		want = min(requests, shards*streamCap)
	}
	deadline := time.Now().Add(10 * time.Second)
	for {
		inFlight, _, _ := server.state()
		if inFlight >= want {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("the server holds %d requests after 10 s, expected %d", inFlight, want)
		}
		time.Sleep(5 * time.Millisecond)
	}
	// Leave time for any further dial while the client is saturated.
	time.Sleep(300 * time.Millisecond)
	var got saturation
	got.dials = dialed.Load()
	_, got.maxInFlight, got.conns = server.state()

	server.releaseAll()
	done := make(chan struct{})
	go func() {
		wg.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(30 * time.Second):
		t.Fatalf("requests still waiting 30 s after the server released them")
	}
	close(errs)
	for err := range errs {
		t.Errorf("request failed: %v", err)
	}
	return got
}

// TestMaxConcurrentStreamsBoundsConnections shows why
// --api-max-concurrent-streams exists. By default, when a shard's connection
// is at the server's stream limit, Go's HTTP/2 client dials another TCP
// connection, so --api-connections=N does not bound the connections under
// load. With the cap at the server's limit, requests wait on their shard and
// the client keeps exactly N connections.
func TestMaxConcurrentStreamsBoundsConnections(t *testing.T) {
	for _, tc := range []struct{ shards, streams, requests int }{
		{shards: 2, streams: 2, requests: 12},
		{shards: 4, streams: 10, requests: 200},
		{shards: 8, streams: 100, requests: 2000},
	} {
		name := fmt.Sprintf("%d connections, server limit %d streams, %d requests", tc.shards, tc.streams, tc.requests)
		t.Run(name, func(t *testing.T) {
			got := connectionsUnderSaturation(t, tc.shards, tc.streams, tc.requests, 0)
			t.Logf("uncapped: %d TCP dials, %d connections at the server, at most %d requests in flight",
				got.dials, got.conns, got.maxInFlight)
			if got.dials <= int64(tc.shards) || got.conns <= tc.shards {
				t.Errorf("uncapped: expected more than %d connections under saturation (Go's HTTP/2 client dials past the stream limit), got %d dials and %d connections",
					tc.shards, got.dials, got.conns)
			}
			if got.maxInFlight != tc.requests {
				t.Errorf("uncapped: expected all %d requests in flight at once, got at most %d", tc.requests, got.maxInFlight)
			}

			got = connectionsUnderSaturation(t, tc.shards, tc.streams, tc.requests, tc.streams)
			t.Logf("capped at %d: %d TCP dials, %d connections at the server, at most %d requests in flight",
				tc.streams, got.dials, got.conns, got.maxInFlight)
			if got.dials != int64(tc.shards) || got.conns != tc.shards {
				t.Errorf("capped: expected exactly %d connections, got %d dials and %d connections", tc.shards, got.dials, got.conns)
			}
			if got.maxInFlight != tc.shards*tc.streams {
				t.Errorf("capped: expected at most %d requests in flight (connections x cap), got %d", tc.shards*tc.streams, got.maxInFlight)
			}
		})
	}
}

// stubRoundTripper answers every request with the response the test sets,
// and counts the requests that reached it.
type stubRoundTripper struct {
	reached atomic.Int64
	respond func(*http.Request) (*http.Response, error)
}

func (s *stubRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	s.reached.Add(1)
	return s.respond(req)
}

type closeRecorder struct {
	io.Reader
	closed atomic.Bool
}

func (c *closeRecorder) Close() error {
	c.closed.Store(true)
	return nil
}

func TestStreamLimitedRoundTripperReleasesSlots(t *testing.T) {
	body := func(text string) io.ReadCloser { return io.NopCloser(strings.NewReader(text)) }
	stub := &stubRoundTripper{respond: func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: http.StatusOK, Body: body("ok")}, nil
	}}
	limited := newStreamLimitedRoundTripper(stub, 1)
	newRequest := func(ctx context.Context) *http.Request {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, "https://example.invalid/", nil)
		if err != nil {
			t.Fatal(err)
		}
		return req
	}
	held := func() int { return len(limited.slots) }

	// Closing the body frees the slot.
	resp, err := limited.RoundTrip(newRequest(context.Background()))
	if err != nil {
		t.Fatal(err)
	}
	if held() != 1 {
		t.Fatalf("expected the open response to hold its slot, %d held", held())
	}
	_ = resp.Body.Close()
	_ = resp.Body.Close()
	if held() != 0 {
		t.Fatalf("expected Close to free the slot once, %d held", held())
	}

	// Reading to EOF frees it too, without a Close.
	resp, err = limited.RoundTrip(newRequest(context.Background()))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := io.ReadAll(resp.Body); err != nil {
		t.Fatal(err)
	}
	if held() != 0 {
		t.Fatalf("expected EOF to free the slot, %d held", held())
	}

	// A transport error frees it, and so does a response without a body.
	stub.respond = func(*http.Request) (*http.Response, error) { return nil, errors.New("refused") }
	if _, err := limited.RoundTrip(newRequest(context.Background())); err == nil {
		t.Fatal("expected the transport's error")
	}
	stub.respond = func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: http.StatusNoContent, Body: http.NoBody}, nil
	}
	if _, err := limited.RoundTrip(newRequest(context.Background())); err != nil {
		t.Fatal(err)
	}
	if held() != 0 {
		t.Fatalf("expected errors and empty bodies to free the slot, %d held", held())
	}

	// With the only slot taken, a request waits, and gives up with its
	// context without reaching the transport, closing its body.
	stub.respond = func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: http.StatusOK, Body: body("held")}, nil
	}
	first, err := limited.RoundTrip(newRequest(context.Background()))
	if err != nil {
		t.Fatal(err)
	}
	reached := stub.reached.Load()
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	waiting := newRequest(ctx)
	reqBody := &closeRecorder{Reader: strings.NewReader("payload")}
	waiting.Body = reqBody
	if _, err := limited.RoundTrip(waiting); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected the waiting request to end with its context, got %v", err)
	}
	if stub.reached.Load() != reached {
		t.Error("a request that never got a slot must not reach the transport")
	}
	if !reqBody.closed.Load() {
		t.Error("a request that gives up must still have its body closed")
	}
	_ = first.Body.Close()
	if held() != 0 {
		t.Fatalf("expected no slot held at the end, %d held", held())
	}
}
