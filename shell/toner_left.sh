#!/usr/bin/env bash
curl -s http://192.168.1.24/sws/app/information/home/home.json | grep -A3 -E 'toner_black|drum_black'
