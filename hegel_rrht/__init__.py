"""Paired sequential stakeout experiments with public context.

The runner generates private trajectories and independent policy seeds.
Agents get the grid and their own seed at reset, then the current context
before acting and a PublicObservation after each action.
"""
